"""Concurrent request tests (fake engine)."""

from __future__ import annotations

import concurrent.futures

from fastapi.testclient import TestClient

from myllama_server.app import create_app
from myllama_server.fake_engine import FakeEngineProxy


def _one(client: TestClient, i: int) -> dict:
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3:1b",
            "messages": [{"role": "user", "content": f"req-{i}"}],
            "max_tokens": 32,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    return {
        "id": body["id"],
        "content": body["choices"][0]["message"]["content"],
        "i": i,
    }


def test_concurrent_1_2_4_8():
    eng = FakeEngineProxy()
    app = create_app(eng)
    with TestClient(app) as client:
        for n in (1, 2, 4, 8):
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                futs = [pool.submit(_one, client, i) for i in range(n)]
                results = [f.result() for f in futs]
            ids = [r["id"] for r in results]
            assert len(ids) == len(set(ids))
            for r in results:
                assert f"req-{r['i']}" in r["content"]
