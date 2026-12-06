import asyncio
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import numpy as np
import pytest
import uvicorn
from bench_http import complete
from fastapi.testclient import TestClient
from scheduler import BusyError, Result, Sampling, Scheduler, sample
from server import MAX_COMPLETION_BYTES, create_app
from starlette.requests import ClientDisconnect
from tokenizers import Tokenizer


class FakeModel:
    context = 64
    vocab = 16
    eos = 0

    def sequence(self):
        return self.native.sequence()

    def step(self, inputs):
        self.calls += 1
        if self.calls == 1 and self.started is not None:
            self.started.set()
            if not self.resume.wait(timeout=5):
                raise RuntimeError("test did not release worker")
        logits = np.zeros((1, self.vocab))
        logits[0, self.token] = 10
        return [logits for _ in inputs]

    def __init__(self, native, token=1, started=None, resume=None):
        self.native = native
        self.token = token
        self.started = started
        self.resume = resume
        self.calls = 0


@pytest.fixture(scope="module")
def native():
    from _engine import Model

    return Model("models/qwen2.5-0.5b")


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.from_file("models/qwen2.5-0.5b/tokenizer.json")


def test_seeded_nucleus_sampling():
    logits = np.array([10.0, 0.0, -3.0])
    settings = Sampling(temperature=0.8, top_p=0.25)
    assert sample(logits, settings, np.random.default_rng(7)) == 0
    scores = np.ones(12)
    left = np.random.default_rng(49)
    right = np.random.default_rng(49)
    settings = Sampling(temperature=1)
    expected = [sample(scores, settings, left) for _ in range(12)]
    assert expected == [sample(scores, settings, right) for _ in range(12)]
    assert len(set(expected)) > 1


def test_admits_during_decode(native):
    async def run():
        started, resume = threading.Event(), threading.Event()
        fake = FakeModel(native, started=started, resume=resume)
        scheduler = Scheduler(fake, max_batch=2, token_budget=2, prefill_chunk=2)
        worker = asyncio.create_task(scheduler.run())
        try:
            first = scheduler.submit([1], 3, Sampling())
            assert await asyncio.to_thread(started.wait, 5)
            second = scheduler.submit([2], 2, Sampling())
            discarded = scheduler.submit([3], 2, Sampling())
            discarded.cancelled = True
            resume.set()
            assert (await asyncio.wait_for(first.events.get(), 5)).finish is None
            assert (await asyncio.wait_for(second.events.get(), 5)).finish is None
            assert (await asyncio.wait_for(second.events.get(), 5)).finish == "length"
            assert fake.calls == 3
            assert discarded.events.empty()
        finally:
            resume.set()
            scheduler.close()
            await worker

    asyncio.run(run())


def test_http_completions_and_sse_agree(native, tokenizer):
    with TestClient(create_app(FakeModel(native), tokenizer)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        body = {"prompt": [3, 4], "max_tokens": 3}
        response = client.post("/v1/completions", json=body)
        assert response.status_code == 200
        completion = response.json()
        assert completion["usage"]["total_tokens"] == 5
        assert completion["choices"][0]["finish_reason"] == "length"
        with client.stream(
            "POST", "/v1/completions", json={**body, "stream": True}
        ) as stream:
            assert stream.status_code == 200
            data = [line.removeprefix("data: ") for line in stream.iter_lines() if line]
        assert data[-1] == "[DONE]"
        choices = [json.loads(message)["choices"][0] for message in data[:-1]]
        assert (
            "".join(item["text"] for item in choices)
            == completion["choices"][0]["text"]
        )
        assert choices[-1]["finish_reason"] == "length"
        assert client.post("/v1/completions", json={"prompt": [17]}).status_code == 422
        assert (
            client.post(
                "/v1/completions", json={"prompt": [2], "model": "x"}
            ).status_code
            == 404
        )


def test_eos_finishes_without_visible_token(native, tokenizer):
    with TestClient(create_app(FakeModel(native, token=0), tokenizer)) as client:
        reply = client.post(
            "/v1/completions", json={"prompt": [3], "max_tokens": 2}
        ).json()
    assert reply["choices"][0]["text"] == ""
    assert reply["choices"][0]["finish_reason"] == "stop"
    assert reply["usage"]["completion_tokens"] == 1


def test_recovers_from_sequence_allocation_failure(native, tokenizer):
    class FailsOnce(FakeModel):
        failed = False

        def sequence(self):
            if not self.failed:
                self.failed = True
                raise MemoryError("sequence allocation failed")
            return super().sequence()

    async def run():
        app = create_app(FailsOnce(native), tokenizer)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                body = {"prompt": [1], "max_tokens": 1}
                failed = await asyncio.wait_for(
                    client.post("/v1/completions", json=body), 5
                )
                assert failed.status_code == 500
                recovered = await asyncio.wait_for(
                    client.post("/v1/completions", json=body), 5
                )
                assert recovered.status_code == 200

    asyncio.run(run())


def test_chunked_body_limit(native, tokenizer):
    fake = FakeModel(native)
    headers = {"Content-Type": "application/json"}
    body = b'{"prompt":[1],"max_tokens":1}'
    padding = b" " * (MAX_COMPLETION_BYTES - len(body))

    async def oversized():
        yield body
        yield padding
        yield b" "

    async def run():
        app = create_app(fake, tokenizer)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                rejected = await client.post(
                    "/v1/completions", content=oversized(), headers=headers
                )
                assert rejected.status_code == 413
                assert fake.calls == 0
                accepted = await client.post(
                    "/v1/completions", content=body + padding, headers=headers
                )
                assert accepted.status_code == 200
                assert fake.calls == 1

    asyncio.run(run())


def test_http_real_qwen_with_usage(native, tokenizer):
    with TestClient(create_app(native, tokenizer, prefill_chunk=2)) as client:
        body = {
            "prompt": "The capital of France is",
            "max_tokens": 4,
            "ignore_eos": True,
        }
        plain = client.post("/v1/completions", json=body).json()
        assert plain["choices"][0]["text"].strip().startswith("Paris")
        body.update(stream=True, stream_options={"include_usage": True})
        with client.stream("POST", "/v1/completions", json=body) as response:
            messages = [
                json.loads(line.removeprefix("data: "))
                for line in response.iter_lines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
        assert messages[-1]["choices"] == []
        assert messages[-1]["usage"] == plain["usage"]
        assert (
            "".join(message["choices"][0]["text"] for message in messages[:-1])
            == plain["choices"][0]["text"]
        )


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_nonfinite_sampling_input_returns_422(native, tokenizer, field):
    with TestClient(
        create_app(FakeModel(native), tokenizer), raise_server_exceptions=False
    ) as client:
        response = client.post(
            "/v1/completions",
            content=f'{{"prompt":[1],"{field}":1e1000}}',
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize(
    "payload",
    [
        rb'{"prompt":"\ud800"}',
        rb'{"prompt":[1],"\ud800":"private-text"}',
        rb'{"prompt":[1],"unknown":"private-text"}',
    ],
)
def test_validation_hides_bad_input(native, tokenizer, payload):
    fake = FakeModel(native)
    with TestClient(create_app(fake, tokenizer)) as client:
        response = client.post(
            "/v1/completions",
            content=payload,
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 422
    assert response.json()["detail"]
    assert "private-text" not in response.text
    assert fake.calls == 0


def test_cancel_during_decode(native):
    async def run():
        started, resume = threading.Event(), threading.Event()
        model = FakeModel(native, started=started, resume=resume)
        scheduler = Scheduler(model, max_batch=2, token_budget=3)
        cancelled = scheduler.submit([1, 2], 3, Sampling())
        survivor = scheduler.submit([4], 2, Sampling())
        worker = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert cancelled.state is not None
            cancelled.cancelled = True
            resume.set()
            assert await asyncio.wait_for(survivor.events.get(), 5) == Result(1)
            assert await asyncio.wait_for(survivor.events.get(), 5) == Result(
                1, "length"
            )
            assert cancelled.state is None
            assert cancelled.events.empty()
            assert survivor.state is None
        finally:
            resume.set()
            scheduler.close()
            await asyncio.wait_for(worker, 5)

    asyncio.run(run())


class FailsFirstStep(FakeModel):
    def step(self, inputs):
        rows = super().step(inputs)
        if self.calls == 1:
            raise RuntimeError("injected decoder failure")
        return rows


def test_recovers_from_failed_batch(native):
    async def run():
        started, resume = threading.Event(), threading.Event()
        model = FailsFirstStep(native, started=started, resume=resume)
        scheduler = Scheduler(model, max_batch=2, token_budget=2)
        batch = [scheduler.submit([token], 2, Sampling()) for token in (3, 4)]
        worker = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert all(job.state is not None for job in batch)
            queued = scheduler.submit([5], 1, Sampling())
            resume.set()
            for job in batch:
                error = await asyncio.wait_for(job.events.get(), 5)
                assert isinstance(error, RuntimeError)
                assert str(error) == "injected decoder failure"
                assert job.state is None
                assert job.events.empty()
            assert await asyncio.wait_for(queued.events.get(), 5) == Result(1, "length")
            assert model.calls == 2
        finally:
            resume.set()
            scheduler.close()
            await asyncio.wait_for(worker, 5)

    asyncio.run(run())


def test_shutdown_releases_jobs(native):
    async def run():
        started, resume = threading.Event(), threading.Event()
        scheduler = Scheduler(
            FakeModel(native, started=started, resume=resume),
            max_batch=1,
            token_budget=1,
        )
        active = scheduler.submit([1, 2], 2, Sampling())
        waiting = scheduler.submit([3], 2, Sampling())
        worker = asyncio.create_task(scheduler.run())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert active.state is not None and waiting.state is None
            scheduler.close()
            scheduler.close()
            with pytest.raises(BusyError):
                scheduler.submit([4], 1, Sampling())
        finally:
            resume.set()
            scheduler.close()
            await asyncio.wait_for(worker, 5)
        for job in (active, waiting):
            assert job.state is None
            assert isinstance(job.events.get_nowait(), BusyError)
            assert job.events.empty()

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_http_recovers_from_decoder_failure(native, tokenizer, stream):
    model = FailsFirstStep(native)
    with TestClient(create_app(model, tokenizer, max_batch=1)) as client:
        response = client.post(
            "/v1/completions", json={"prompt": [2], "max_tokens": 1, "stream": stream}
        )
        assert "injected decoder failure" not in response.text
        if stream:
            assert response.status_code == 200
            events = [
                line[6:]
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert events[-1] == "[DONE]"
            assert [json.loads(event) for event in events[:-1]] == [
                {"error": {"message": "inference failed", "type": "server_error"}}
            ]
        else:
            assert response.status_code == 500
            assert response.json() == {"detail": "inference failed"}

        retry = client.post("/v1/completions", json={"prompt": [2], "max_tokens": 1})
        assert retry.status_code == 200
        assert retry.json()["usage"]["completion_tokens"] == 1


def test_queue_recovers_from_overload(native, tokenizer):
    started, resume = threading.Event(), threading.Event()
    model = FakeModel(native, started=started, resume=resume)
    app = create_app(model, tokenizer, max_batch=1, max_pending=1)
    body = {"prompt": [2], "max_tokens": 1}
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(client.post, "/v1/completions", json=body)
        try:
            assert started.wait(5)
            waiting = client.portal.call(app.state.scheduler.submit, [3], 1, Sampling())
            overload = client.post("/v1/completions", json=body)
            assert overload.status_code == 503
        finally:
            resume.set()
        assert running.result(timeout=5).status_code == 200
        assert client.post("/v1/completions", json=body).status_code == 200
        assert client.portal.call(waiting.events.get_nowait) == Result(1, "length")
        assert model.calls == 3


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": []},
        {"prompt": [[1]]},
        {"prompt": [True]},
        {"prompt": [1.0]},
        {"prompt": [0, -1]},
        {"prompt": [1], "max_tokens": 0},
        {"prompt": [1], "max_tokens": 513},
        {"prompt": [1], "top_p": 0},
        {"prompt": [1], "seed": 2**64},
        {"prompt": [1], "stream_options": {"usage": True}},
    ],
)
def test_rejects_invalid_completion(native, tokenizer, body):
    model = FakeModel(native)
    with TestClient(create_app(model, tokenizer)) as client:
        response = client.post("/v1/completions", json=body)
    assert response.status_code == 422
    assert model.calls == 0


def test_context_boundary(native, tokenizer):
    model = FakeModel(native)
    with TestClient(create_app(model, tokenizer, prefill_chunk=64)) as client:
        exact = client.post(
            "/v1/completions",
            json={
                "prompt": [2] * 63,
                "max_tokens": 1,
                "temperature": 2,
                "seed": 2**64 - 1,
            },
        )
        assert exact.status_code == 200
        assert exact.json()["usage"]["total_tokens"] == model.context
        over = client.post(
            "/v1/completions", json={"prompt": [2] * 63, "max_tokens": 2}
        )
        assert over.status_code == 422
        assert model.calls == 1


def test_sse_buffers_partial_utf8(native, tokenizer):
    text = "𐍈"
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    assert len(tokens) > 1

    class ScriptedTokens(FakeModel):
        vocab = native.vocab
        eos = native.eos

        def step(self, inputs):
            self.token = tokens[self.calls]
            return super().step(inputs)

    body = {
        "prompt": [1],
        "max_tokens": len(tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with TestClient(create_app(ScriptedTokens(native), tokenizer)) as client:
        response = client.post("/v1/completions", json=body)
    assert response.status_code == 200
    events = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    first, finished, usage = map(json.loads, events[:-1])
    assert first["choices"][0]["text"] == text
    assert finished["choices"][0]["finish_reason"] == "length"
    assert usage["choices"] == []
    assert usage["usage"]["completion_tokens"] == len(tokens)


@contextmanager
def live_server(app):
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws="none"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        worker = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        worker.start()
        try:
            deadline = time.monotonic() + 10
            with httpx.Client(base_url=url, trust_env=False, timeout=0.5) as client:
                while (
                    not server.started
                    and worker.is_alive()
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                assert server.started, "Uvicorn did not start"
                assert client.get("/health").json() == {"status": "ready"}
            yield url
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            assert not worker.is_alive(), "Uvicorn did not shut down"


@pytest.fixture
def live_url(native, tokenizer):
    app = create_app(native, tokenizer, max_batch=2, token_budget=4, prefill_chunk=2)
    with live_server(app) as url:
        yield url


def test_failed_sse_headers_cancel_job(native, tokenizer, monkeypatch):
    async def run():
        app = create_app(FakeModel(native), tokenizer)
        async with app.router.lifespan_context(app):
            scheduler = app.state.scheduler
            submit = scheduler.submit
            jobs = []

            def capture(*args):
                job = submit(*args)
                jobs.append(job)
                return job

            monkeypatch.setattr(scheduler, "submit", capture)
            scope = {
                "type": "http",
                "asgi": {"spec_version": "2.4"},
                "http_version": "1.1",
                "method": "POST",
                "path": "/v1/completions",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }

            async def receive():
                return {"type": "http.request", "body": b'{"prompt":[1],"stream":true}'}

            async def send(message):
                assert message["type"] == "http.response.start"
                raise BrokenPipeError

            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
            assert len(jobs) == 1 and jobs[0].cancelled
            assert jobs[0].generated == 0

    asyncio.run(run())


def test_disconnected_socket_releases_batch_slot(native, tokenizer):
    started, resume = threading.Event(), threading.Event()
    fake = FakeModel(native, started=started, resume=resume)
    app = create_app(fake, tokenizer, max_batch=1, token_budget=1)
    with live_server(app) as url:
        try:
            host, port = url.removeprefix("http://").split(":")
            body = b'{"prompt":[1],"max_tokens":60,"stream":true}'
            with socket.create_connection((host, int(port)), timeout=5) as peer:
                headers = (
                    f"POST /v1/completions HTTP/1.1\r\nHost: {host}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                )
                peer.sendall(headers.encode("ascii") + body)
                assert started.wait(timeout=5)
                with peer.makefile("rb") as reply:
                    assert b"200 OK" in reply.readline()
                job = app.state.scheduler.active[0]
            deadline = time.monotonic() + 5
            while not job.cancelled and time.monotonic() < deadline:
                time.sleep(0.01)
            assert job.cancelled
        finally:
            resume.set()
        with httpx.Client(base_url=url, trust_env=False, timeout=5) as client:
            response = client.post(
                "/v1/completions", json={"prompt": [1], "max_tokens": 1}
            )
        assert response.status_code == 200
        assert job.state is None
        assert fake.calls == 2


def test_concurrent_streams_match_isolated_requests(live_url, tokenizer):
    async def run():
        path = "/v1/completions"
        prompts = ["The capital of France is", "The opposite of hot is"]
        async with httpx.AsyncClient(
            base_url=live_url, trust_env=False, timeout=10
        ) as client:
            bodies = [
                {
                    "prompt": prompt,
                    "max_tokens": 4,
                    "ignore_eos": True,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "seed": 701 + index,
                }
                for index, prompt in enumerate(prompts)
            ]
            isolated = []
            for body in bodies:
                response = await client.post(path, json=body)
                response.raise_for_status()
                isolated.append(response.json())
            assert (
                isolated[0]["choices"][0]["text"] != isolated[1]["choices"][0]["text"]
            )

            async def stream_from_token_ids(index):
                ids = tokenizer.encode(prompts[index], add_special_tokens=False).ids
                body = {
                    **bodies[index],
                    "prompt": ids,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                async with client.stream("POST", path, json=body) as response:
                    response.raise_for_status()
                    assert response.headers["content-type"].startswith(
                        "text/event-stream"
                    )
                    events = [
                        line[6:]
                        async for line in response.aiter_lines()
                        if line.startswith("data: ")
                    ]
                assert events[-1] == "[DONE]"
                packets = [json.loads(event) for event in events[:-1]]
                expected = isolated[index]
                assert (
                    "".join(p["choices"][0]["text"] for p in packets[:-1])
                    == expected["choices"][0]["text"]
                )
                assert packets[-2]["choices"][0]["finish_reason"] == "length"
                assert packets[-1]["choices"] == []
                assert packets[-1]["usage"] == expected["usage"]
                assert {p["id"] for p in packets} == {packets[-1]["id"]}
                return packets[-1]["id"]

            first, second = await asyncio.gather(
                *(stream_from_token_ids(i) for i in range(2))
            )
            assert len({first, second, *(row["id"] for row in isolated)}) == 4
            ids = tokenizer.encode(prompts[0], add_special_tokens=False).ids
            observed = await complete(client, "native", ids, 4, "qwen2.5-0.5b")
            assert observed.first <= observed.last

    asyncio.run(run())


def test_decode_budget_and_prefill_rotation(native):
    class RecordingScheduler(Scheduler):
        def __init__(self):
            super().__init__(FakeModel(native), max_batch=3, token_budget=5)
            self.calls = []

        def _step(self, entries):
            self.calls.append([(tokens, emit) for _, tokens, emit in entries])
            return super()._step(entries)

    async def run():
        scheduler = RecordingScheduler()
        decode = scheduler.submit([1], 4, Sampling())
        left = scheduler.submit([2, 3, 4, 5, 6], 1, Sampling())
        right = scheduler.submit([7, 8, 9, 10, 11], 1, Sampling())
        worker = asyncio.create_task(scheduler.run())
        try:
            for _ in range(3):
                assert await asyncio.wait_for(decode.events.get(), 5) == Result(1)
            assert await asyncio.wait_for(decode.events.get(), 5) == Result(1, "length")
            assert await asyncio.wait_for(left.events.get(), 5) == Result(1, "length")
            assert await asyncio.wait_for(right.events.get(), 5) == Result(1, "length")

            assert scheduler.calls == [
                [([1], True), ([2, 3, 4], False), ([7], False)],
                [([5, 6], True), ([8, 9], False), ([1], True)],
                [([10, 11], True), ([1], True)],
                [([1], True)],
            ]
        finally:
            scheduler.close()
            await asyncio.wait_for(worker, 5)

    asyncio.run(run())
