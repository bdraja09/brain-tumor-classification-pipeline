"""Contrat partagé : chaque service doit annoncer sa build et exposer Prometheus."""

import pytest

from tests.conftest import make_fake_tensorflow


@pytest.mark.parametrize("service", ["detection", "segmentation", "classification", "agent"])
def test_every_service_exposes_version_and_metrics(load_service, tmp_path, service):
    env = {
        "NODE_NAME": f"{service}-test",
        "AGENT_NAME": f"{service}-test",
        "DATA_DIR": str(tmp_path / service),
        "IMAGE_VERSION": "test-version",
        "GIT_SHA": "abc123",
        "BUILD_TIME": "2026-01-02T03:04:05Z",
        "PEER_URL": "",
    }
    fake_tf = make_fake_tensorflow() if service == "detection" else None
    module = load_service(service, env=env, fake_tf=fake_tf)
    routes = {route.path: route for route in module.app.routes if "GET" in getattr(route, "methods", set())}
    assert "/version" in routes
    assert "/metrics" in routes

    body = routes["/version"].endpoint()
    metrics = routes["/metrics"].endpoint()
    metrics_text = metrics.body.decode()

    assert body["service"] == service
    assert body["node"] == f"{service}-test"
    assert body["version"] == "test-version"
    assert body["git_sha"] == "abc123"
    assert body["build_time"] == "2026-01-02T03:04:05Z"
    assert body["python"]
    assert body["libs_clés"]
    assert metrics.status_code == 200
    assert "fog_build_info" in metrics_text
    assert 'version="test-version"' in metrics_text
    assert 'git_sha="abc123"' in metrics_text
    assert " 1.0" in metrics_text
