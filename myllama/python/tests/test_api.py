"""API tests against FakeEngineProxy (no GGUF)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from myllama_server.app import create_app
from myllama_server.fake_engine import FakeEngineProxy


@pytest.fixture
def client():
    eng = FakeEngineProxy()
    app = create_app(eng)
    with TestClient(app) as c:
        yield c, eng


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["engine_ready"] is True


def test_models(client):
    c, _ = client
    r = c.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data[0]["id"] == "gemma3:1b"
    assert data[0]["owned_by"] == "myllama"


def test_chat_completion_schema(client):
    c, _ = client
    r = c.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3:1b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "temperature": 0,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "echo:hi" in body["choices"][0]["message"]["content"]
    assert "usage" in body
    assert body["usage"]["prompt_tokens"] >= 1
    assert body["usage"]["completion_tokens"] >= 1


def test_invalid_model(client):
    c, _ = client
    r = c.post(
        "/v1/chat/completions",
        json={
            "model": "nope",
            "messages": [{"role": "user", "content": "x"}],
        },
    )
    assert r.status_code == 404
    assert "error" in r.json()


def test_missing_messages(client):
    c, _ = client
    r = c.post("/v1/chat/completions", json={"model": "gemma3:1b", "messages": []})
    assert r.status_code == 400


def test_engine_unavailable():
    eng = FakeEngineProxy(fail_submit=True)
    app = create_app(eng)
    with TestClient(app) as c:
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "gemma3:1b",
                "messages": [{"role": "user", "content": "x"}],
            },
        )
        assert r.status_code in (400, 500, 503)


def test_streaming_sse(client):
    c, _ = client
    with c.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "gemma3:1b",
            "messages": [{"role": "user", "content": "stream please"}],
            "stream": True,
            "max_tokens": 64,
        },
    ) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")
        raw = "".join(r.iter_text())
    assert "data: " in raw
    assert "data: [DONE]" in raw
    assert "chat.completion.chunk" in raw
    # At least one content delta
    lines = [ln for ln in raw.splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
    payloads = [json.loads(ln[6:]) for ln in lines]
    contents = [
        p["choices"][0]["delta"].get("content", "")
        for p in payloads
        if p["choices"][0].get("delta")
    ]
    assert any(contents)
    assert payloads[-1]["choices"][0]["finish_reason"] in ("stop", "error", "cancelled")


def test_metrics(client):
    c, _ = client
    c.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3:1b",
            "messages": [{"role": "user", "content": "m"}],
            "max_tokens": 8,
        },
    )
    r = c.get("/metrics")
    assert r.status_code == 200
    m = r.json()
    assert m["total_requests"] >= 1
    assert "peak_batch_size" in m
