"""FastAPI OpenAI-compatible HTTP layer over MyLlamaEngine."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from myllama_server.engine_proxy import EngineProxy

_engine: Optional[EngineProxy] = None
_shutting_down = False


def get_engine() -> EngineProxy:
    if _engine is None or not _engine.is_loaded:
        raise HTTPException(
            status_code=503,
            detail={"error": {"message": "model not loaded", "type": "server_error"}},
        )
    if _shutting_down:
        raise HTTPException(
            status_code=503,
            detail={"error": {"message": "server shutting down", "type": "server_error"}},
        )
    return _engine


def create_app(engine: Optional[EngineProxy] = None) -> FastAPI:
    global _engine
    if engine is not None:
        _engine = engine

    app = FastAPI(title="myllama", version="0.1.0")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        eng = _engine
        loaded = bool(eng and eng.is_loaded)
        return {
            "status": "ok" if loaded and not _shutting_down else "degraded",
            "server": "myllama_server",
            "model_loaded": loaded,
            "engine_ready": loaded and not _shutting_down,
            "model": eng.model_alias if eng else None,
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        eng = get_engine()
        return {
            "object": "list",
            "data": [
                {
                    "id": eng.model_alias,
                    "object": "model",
                    "owned_by": "myllama",
                }
            ],
        }

    @app.get("/metrics")
    def metrics() -> Dict[str, Any]:
        eng = get_engine()
        return eng.metrics()

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request):
        eng = get_engine()
        if not body.messages:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "missing messages",
                        "type": "invalid_request_error",
                    }
                },
            )
        alias = eng.model_alias
        if body.model and body.model != alias:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": f"unknown model: {body.model}",
                        "type": "invalid_request_error",
                    }
                },
            )

        messages = [{"role": m.role, "content": m.content or ""} for m in body.messages]
        if not any((m.get("content") or "").strip() for m in messages):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": "empty message content",
                        "type": "invalid_request_error",
                    }
                },
            )

        try:
            req_id = await asyncio.to_thread(
                eng.submit,
                messages,
                model=body.model or alias,
                max_tokens=body.max_tokens or 0,
                temperature=body.temperature if body.temperature is not None else 0.0,
                top_p=body.top_p if body.top_p is not None else 1.0,
                stop=body.stop if isinstance(body.stop, list) else ([body.stop] if body.stop else None),
                stream=bool(body.stream),
            )
        except RuntimeError as e:
            msg = str(e)
            code = 404 if "unknown model" in msg else 400
            raise HTTPException(
                status_code=code,
                detail={"error": {"message": msg, "type": "invalid_request_error"}},
            ) from e

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        if body.stream:
            return StreamingResponse(
                _stream_sse(eng, req_id, completion_id, alias, request),
                media_type="text/event-stream",
            )

        result = await asyncio.to_thread(eng.wait, req_id, -1)
        if not result.ok:
            err = result.error or "inference failed"
            status = 503 if "alloc" in err.lower() or "kv" in err.lower() else 500
            raise HTTPException(
                status_code=status,
                detail={"error": {"message": err, "type": "server_error"}},
            )

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": alias,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": result.finish_reason or "stop",
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
        }

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_: Request, exc: HTTPException):
        detail = exc.detail
        if isinstance(detail, dict) and "error" in detail:
            body = detail
        else:
            body = {"error": {"message": str(detail), "type": "invalid_request_error"}}
        return JSONResponse(status_code=exc.status_code, content=body)

    return app


async def _stream_sse(
    eng: EngineProxy,
    req_id: int,
    completion_id: str,
    model: str,
    request: Request,
) -> AsyncIterator[str]:
    created = int(time.time())
    # Role chunk first (OpenAI style).
    first = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
        ],
    }
    yield f"data: {json.dumps(first)}\n\n"

    finish_reason = "stop"
    try:
        while True:
            if await request.is_disconnected():
                await asyncio.to_thread(eng.cancel, req_id)
                break
            chunk = await asyncio.to_thread(eng.poll_stream, req_id, 50)
            if chunk is None:
                await asyncio.sleep(0.01)
                continue
            if chunk.done:
                finish_reason = chunk.finish_reason or "stop"
                break
            if not chunk.text:
                continue
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk.text},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(payload)}\n\n"

        final = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"
    except asyncio.CancelledError:
        await asyncio.to_thread(eng.cancel, req_id)
        raise


class ChatMessageIn(BaseModel):
    role: str
    content: Optional[str] = ""


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: List[ChatMessageIn] = Field(default_factory=list)
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
