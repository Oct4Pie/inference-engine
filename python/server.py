"""A local OpenAI-compatible text completions server."""

import argparse
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import uvicorn
from _engine import Model
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr
from scheduler import BusyError, Decoder, Job, Result, Sampling, Scheduler
from starlette.types import ASGIApp, Receive, Scope, Send
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

MODEL_ID = "qwen2.5-0.5b"
LOG = logging.getLogger(__name__)
MAX_COMPLETION_BYTES = 2 * 1024 * 1024


class CompletionBodyLimit:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/v1/completions"
        ):
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_COMPLETION_BYTES:
                await JSONResponse(
                    status_code=413, content={"detail": "request body too large"}
                )(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        # Forward disconnects to StreamingResponse after replaying the body.
        received_body = False

        async def replay():
            nonlocal received_body
            if received_body:
                return await receive()
            received_body = True
            payload = bytes(body)
            body.clear()
            return {"type": "http.request", "body": payload}

        await self.app(scope, replay, send)


class CompletionStream(StreamingResponse):
    def __init__(self, events: AsyncIterator[str], job: Job):
        super().__init__(
            events,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self.job = job

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.job.cancelled = True


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = MODEL_ID
    prompt: StrictStr | list[StrictInt]
    max_tokens: int = Field(default=32, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0, le=2, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    seed: int | None = Field(default=None, ge=0, le=2**64 - 1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False


def create_app(model: Decoder, tokenizer: Tokenizer, **limits: int) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        scheduler = Scheduler(model, **limits)
        worker = asyncio.create_task(scheduler.run())
        app.state.scheduler = scheduler
        try:
            yield
        finally:
            scheduler.close()
            await worker

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(CompletionBodyLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError):
        # Omitting input values avoids echoing private text or serializing non-finite numbers.
        detail = [
            {key: item[key] for key in ("loc", "msg", "type")}
            for item in error.errors()
        ]
        return Response(
            json.dumps({"detail": detail}),
            status_code=422,
            media_type="application/json",
        )

    @app.get("/health")
    async def health():
        return {"status": "ready"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}

    @app.post("/v1/completions")
    async def complete(body: Completion, request: Request):
        if body.model != MODEL_ID:
            raise HTTPException(404, "unknown model")
        if isinstance(body.prompt, str):
            try:
                body.prompt.encode("utf-8")
            except UnicodeEncodeError as error:
                raise HTTPException(422, "prompt must be valid UTF-8") from error
            prompt = tokenizer.encode(body.prompt, add_special_tokens=False).ids
        else:
            prompt = body.prompt
        if not prompt or any(t < 0 or t >= model.vocab for t in prompt):
            raise HTTPException(422, "prompt must contain valid tokens")
        if len(prompt) + body.max_tokens > model.context:
            raise HTTPException(422, "prompt and max_tokens exceed context size")
        try:
            job = app.state.scheduler.submit(
                prompt,
                body.max_tokens,
                Sampling(
                    body.temperature,
                    body.top_p,
                    body.seed,
                    body.ignore_eos,
                ),
            )
        except BusyError as error:
            raise HTTPException(503, str(error)) from error

        def packet(text, finish):
            return {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [
                    {
                        "text": text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": finish,
                    },
                ],
            }

        def usage() -> dict[str, int]:
            return {
                "prompt_tokens": len(prompt),
                "completion_tokens": job.generated,
                "total_tokens": len(prompt) + job.generated,
            }

        async def receive() -> Result:
            while True:
                try:
                    event = await asyncio.wait_for(job.events.get(), 0.25)
                except TimeoutError:
                    if not body.stream and await request.is_disconnected():
                        raise HTTPException(499, "client disconnected")
                    continue
                if isinstance(event, Exception):
                    LOG.error(
                        "inference failed",
                        exc_info=(type(event), event, event.__traceback__),
                    )
                    raise HTTPException(500, "inference failed")
                return event

        completion_id = f"cmpl-{uuid4().hex}"
        created = int(time.time())
        if body.stream:

            async def stream():
                decoder = DecodeStream(skip_special_tokens=True)
                ids, chunks = [], []
                try:
                    while True:
                        event = await receive()
                        if event.token is not None:
                            ids.append(event.token)
                            text = decoder.step(tokenizer, event.token)
                            if text:
                                chunks.append(text)
                                yield f"data: {json.dumps(packet(text, None))}\n\n"
                        if event.finish:
                            decoded = tokenizer.decode(ids, skip_special_tokens=True)
                            tail = decoded[len("".join(chunks)) :]
                            yield f"data: {json.dumps(packet(tail, event.finish))}\n\n"
                            if (
                                body.stream_options
                                and body.stream_options.include_usage
                            ):
                                summary = {
                                    **packet("", None),
                                    "choices": [],
                                    "usage": usage(),
                                }
                                yield f"data: {json.dumps(summary)}\n\n"
                            yield "data: [DONE]\n\n"
                            return
                except HTTPException as error:
                    payload = json.dumps(
                        {"error": {"message": error.detail, "type": "server_error"}}
                    )
                    yield f"data: {payload}\n\n"
                    yield "data: [DONE]\n\n"

            return CompletionStream(stream(), job)

        ids = []
        try:
            while True:
                event = await receive()
                if event.token is not None:
                    ids.append(event.token)
                if event.finish:
                    result = packet(
                        tokenizer.decode(ids, skip_special_tokens=True), event.finish
                    )
                    result["usage"] = usage()
                    return result
        finally:
            job.cancelled = True

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/qwen2.5-0.5b"))
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--format", choices=["fp32", "int8", "int4"], default="fp32")
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--attention", choices=["naive", "tiled"], default="tiled")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=128)
    parser.add_argument("--prefill-chunk", type=int, default=32)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    model = Model(
        str(args.model_dir),
        args.backend,
        args.format,
        args.group,
        args.page_size,
        args.attention == "tiled",
    )
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    app = create_app(
        model,
        tokenizer,
        max_batch=args.max_batch,
        token_budget=args.token_budget,
        prefill_chunk=args.prefill_chunk,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
