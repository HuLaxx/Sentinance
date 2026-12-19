"""AWS Lambda entry point: Kinesis price stream → S3 raw landing zone.

It is deployed by ``infra/terraform/landing`` with a Kinesis event source
mapping that sets ``ReportBatchItemFailures``, bisect-on-error and an SQS
on-failure destination. The same zip runs on LocalStack in CI. LocalStack
injects ``AWS_ENDPOINT_URL`` (or ``LOCALSTACK_HOSTNAME``), so the code needs
no test-only branch beyond picking up that endpoint.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import Any

from landing import process_batch, records_from_lambda_event

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

_S3_CLIENT: Any = None


def endpoint_url() -> str | None:
    """Return the AWS endpoint override, if one is configured (LocalStack only)."""
    explicit = os.environ.get("AWS_ENDPOINT_URL")
    if explicit:
        return explicit
    host = os.environ.get("LOCALSTACK_HOSTNAME")
    if host:
        return f"http://{host}:{os.environ.get('EDGE_PORT', '4566')}"
    return None


def s3_client() -> Any:
    global _S3_CLIENT
    if _S3_CLIENT is None:
        import boto3
        from botocore.config import Config

        endpoint = endpoint_url()
        config = Config(
            retries={"max_attempts": 5, "mode": "standard"},
            s3={"addressing_style": "path"} if endpoint else {},
        )
        _S3_CLIENT = boto3.client("s3", endpoint_url=endpoint, config=config)
    return _S3_CLIENT


def make_put_object(client: Any, bucket: str):
    def put(key: str, body: bytes, metadata: Mapping[str, str]) -> None:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType="application/x-ndjson",
            ContentEncoding="gzip",
            Metadata=dict(metadata),
        )

    return put


def lambda_handler(event: Mapping[str, Any], context: Any) -> dict[str, Any]:
    bucket = os.environ["LANDING_BUCKET"]
    records = records_from_lambda_event(event)
    result = process_batch(records, make_put_object(s3_client(), bucket))
    logger.info(json.dumps({"msg": "landing_batch", **result.summary()}))
    if result.objects_failed:
        logger.warning(
            json.dumps(
                {"msg": "landing_partial_failure", "keys": result.objects_failed}
            )
        )
    return {"batchItemFailures": result.batch_item_failures}
