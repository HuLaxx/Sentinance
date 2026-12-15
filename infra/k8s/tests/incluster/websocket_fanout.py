"""Runs in the toolbox pod: one Redis message must reach a client on every pod.

usage: python - MARKER POD_IP [POD_IP ...]
"""

import asyncio
import json
import sys

import redis.asyncio as redis
import websockets

ORIGIN = "https://sentinance.test"


async def connect(ip: str, origin: str):
    # The URI gives the Host header; host= gives the pod to connect to.
    return await websockets.connect(
        "ws://api:8000/ws/prices",
        host=ip,
        port=8000,
        origin=origin,
        open_timeout=20,
        max_size=None,
        proxy=None,
    )


async def main(marker: str, ips: list[str]) -> None:
    result: dict = {"delivered": [], "foreign_origin_refused": False}
    try:
        stranger = await connect(ips[0], "https://evil.example")
        await stranger.close()
    except websockets.InvalidHandshake:
        result["foreign_origin_refused"] = True

    clients = {ip: await connect(ip, ORIGIN) for ip in ips}

    async def wait_for_marker(ip: str) -> None:
        async for message in clients[ip]:
            if marker in message:
                result["delivered"].append(ip)
                return

    waits = [asyncio.create_task(wait_for_marker(ip)) for ip in ips]
    broker = redis.from_url("redis://redis:6379/0")
    result["subscribers"] = await broker.publish(
        "sentinance:updates", json.dumps({"type": "smoke", "marker": marker})
    )
    await asyncio.wait(waits, timeout=45)
    for wait in waits:
        wait.cancel()
    for client in clients.values():
        await client.close()
    await broker.close()
    print(json.dumps(result))


asyncio.run(main(sys.argv[1], sys.argv[2:]))
