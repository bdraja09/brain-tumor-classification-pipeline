import asyncio

import httpx
import pytest
from prometheus_client import REGISTRY


class FakeResponse:
    def __init__(self, url: str, *, status_code: int = 200, body: dict | None = None):
        self.request = httpx.Request("POST", url)
        self.status_code = status_code
        self._body = body or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = httpx.Response(self.status_code, request=self.request)
            raise httpx.HTTPStatusError("request failed", request=self.request, response=response)

    def json(self) -> dict:
        return self._body


def test_call_node_uses_replica_after_transport_failure(load_service):
    module = load_service("agent", env={
        "AGENT_NAME": "agent-b",
        "MACHINE_NAME": "machine-b",
        "NODE_RETRIES": "1",
        "NODE_RETRY_PAUSE_S": "0",
    })
    requested = []

    class Client:
        async def post(self, url, files):
            requested.append(url)
            assert files["file"][1] == b"image"
            if "local" in url:
                request = httpx.Request("POST", url)
                raise httpx.ConnectError("node unavailable", request=request)
            return FakeResponse(url, body={"node": "detection-1"})

    result = asyncio.run(module.call_node(
        Client(), "job-1", "detection",
        ["http://local", "http://replica"], "/detect", b"image",
    ))

    assert requested == ["http://local/detect", "http://replica/detect"]
    assert result["node"] == "detection-1"
    assert REGISTRY.get_sample_value(
        "fog_agent_node_failovers_total",
        {
            "machine": "machine-b",
            "step": "detection",
            "to_node": "detection-1",
            "reason": "ConnectError",
        },
    ) == 1


def test_call_node_does_not_fail_over_for_client_error(load_service):
    module = load_service("agent", env={
        "AGENT_NAME": "agent-b",
        "MACHINE_NAME": "machine-b",
        "NODE_RETRIES": "1",
        "NODE_RETRY_PAUSE_S": "0",
    })
    requested = []

    class Client:
        async def post(self, url, files):
            requested.append(url)
            assert files["file"][1] == b"image"
            return FakeResponse(url, status_code=400)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(module.call_node(
            Client(), "job-2", "detection",
            ["http://local", "http://replica"], "/detect", b"image",
        ))

    assert requested == ["http://local/detect"]
