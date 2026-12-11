"""Prefix-cache metrics surface through /metrics (fake + optional real)."""

from fastapi.testclient import TestClient

from myllama_server.app import create_app
from myllama_server.fake_engine import FakeEngineProxy


def test_metrics_prefix_fields_present():
    eng = FakeEngineProxy()
    eng._metrics["prefix_cache_enabled"] = True
    eng._metrics["prefix_hits"] = 2
    eng._metrics["prefix_misses"] = 1
    eng._metrics["prefix_tokens_reused"] = 40
    app = create_app(eng)
    with TestClient(app) as c:
        m = c.get("/metrics").json()
        assert m["prefix_cache_enabled"] is True
        assert m["prefix_hits"] == 2
        assert m["prefix_tokens_reused"] == 40
