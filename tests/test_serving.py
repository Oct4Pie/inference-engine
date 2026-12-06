import asyncio
import json
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scheduler import Sampling, Scheduler, sample
from server import create_app
from tokenizers import Tokenizer


class FakeModel:
    context = 64
    vocab = 16
    eos = 0

    def sequence(self):
        # Use native sequence instances to exercise the binding boundary.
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


def test_sampling_is_seeded_and_respects_nucleus():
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


def test_new_request_admitted_while_first_is_decoding(native):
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
        with client.stream("POST", "/v1/completions", json={**body, "stream": True}) as stream:
            assert stream.status_code == 200
            data = [line.removeprefix("data: ") for line in stream.iter_lines() if line]
        assert data[-1] == "[DONE]"
        choices = [json.loads(message)["choices"][0] for message in data[:-1]]
        assert "".join(item["text"] for item in choices) == completion["choices"][0]["text"]
        assert choices[-1]["finish_reason"] == "length"
        assert client.post("/v1/completions", json={"prompt": [17]}).status_code == 422
        assert client.post("/v1/completions", json={"prompt": [2], "model": "x"}).status_code == 404


def test_eos_finishes_without_visible_token(native, tokenizer):
    with TestClient(create_app(FakeModel(native, token=0), tokenizer)) as client:
        reply = client.post("/v1/completions", json={"prompt": [3], "max_tokens": 2}).json()
    assert reply["choices"][0]["text"] == ""
    assert reply["choices"][0]["finish_reason"] == "stop"
    assert reply["usage"]["completion_tokens"] == 1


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
