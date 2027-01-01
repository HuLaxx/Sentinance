"""Read-only view of the forecast model registry: production version and audit status."""

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

from model_registry import ModelRegistry

router = APIRouter(tags=["Model operations"])


@router.get("/api/v1/model-ops/registry")
def model_registry_status() -> dict:
    """Serve only an operator-configured registry, and only if its audit log verifies."""
    root = os.getenv("SENTINANCE_MODEL_REGISTRY_DIR")
    if not root:
        raise HTTPException(status_code=503, detail="Model registry not configured")
    try:
        registry = ModelRegistry(Path(root), create=False)
        audit = registry.verify()
        state = registry.state()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=503, detail="Model registry failed verification"
        ) from exc
    return {
        "production": state["production"],
        "versions": [
            {"version": version, **meta}
            for version, meta in sorted(state["versions"].items())
        ],
        "previous_production": state["previous_production"],
        "audit": {**audit, "verified": True},
    }
