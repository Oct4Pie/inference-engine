import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from _engine import Input, Sequence


class Decoder(Protocol):
    @property
    def vocab(self) -> int: ...

    @property
    def eos(self) -> int: ...

    @property
    def context(self) -> int: ...

    def sequence(self) -> Sequence: ...

    def step(self, batch: list[Input]) -> list[np.ndarray]: ...


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    ignore_eos: bool = False


def sample(logits: np.ndarray, settings: Sampling, rng: np.random.Generator) -> int:
    if settings.temperature == 0:
        return int(logits.argmax())
    shifted = logits.astype(np.float64) - float(logits.max())
    probabilities = np.exp(shifted / settings.temperature)
    probabilities /= probabilities.sum()
    if settings.top_p < 1:
        order = np.argsort(-probabilities, kind="stable")
        ordered = probabilities[order]
        size = np.searchsorted(np.cumsum(ordered), settings.top_p) + 1
        keep = order[:size]
        return int(rng.choice(keep, p=probabilities[keep] / probabilities[keep].sum()))
    return int(rng.choice(len(logits), p=probabilities))


@dataclass
class Result:
    token: int | None
    finish: str | None = None


@dataclass
class Job:
    prompt: list[int]
    limit: int
    settings: Sampling
    events: asyncio.Queue[Result | Exception] = field(default_factory=asyncio.Queue)
    state: Sequence | None = None
    cursor: int = 0
    generated: int = 0
    pending: int | None = None
    cancelled: bool = False

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.settings.seed)


class BusyError(RuntimeError):
    pass


class Scheduler:
    def __init__(
        self,
        model: Decoder,
        max_batch: int = 32,
        token_budget: int = 128,
        prefill_chunk: int = 32,
        max_pending: int = 128,
    ):
        if min(max_batch, prefill_chunk, max_pending) < 1 or token_budget < max_batch:
            raise ValueError(
                "positive limits and token_budget >= max_batch are required"
            )
        self.model = model
        self.max_batch = max_batch
        self.token_budget = token_budget
        self.prefill_chunk = prefill_chunk
        self.max_pending = max_pending
        self.waiting: deque[Job] = deque()
        self.active: deque[Job] = deque()
        self.wake = asyncio.Event()
        self.closing = False

    def submit(self, prompt: list[int], limit: int, settings: Sampling) -> Job:
        if not self.closing and len(self.waiting) >= self.max_pending:
            self._prune_waiting()
        if self.closing or len(self.waiting) >= self.max_pending:
            raise BusyError("inference queue is full or shutting down")
        job = Job(prompt, limit, settings)
        self.waiting.append(job)
        self.wake.set()
        return job

    def close(self) -> None:
        self.closing = True
        self.wake.set()

    def _prune_waiting(self) -> None:
        self.waiting = deque(job for job in self.waiting if not job.cancelled)

    def _admit(self) -> None:
        for job in self.active:
            if job.cancelled:
                job.state = None
        self.active = deque(job for job in self.active if not job.cancelled)
        self._prune_waiting()
        while self.waiting and len(self.active) < self.max_batch:
            job = self.waiting.popleft()
            try:
                job.state = self.model.sequence()
            except Exception as error:
                job.events.put_nowait(error)
                job.cancelled = True
                continue
            self.active.append(job)

    def _step(self, entries: list[tuple[Job, list[int], bool]]) -> list[int | None]:
        inputs = []
        for job, tokens, emit in entries:
            assert job.state is not None
            inputs.append(Input(job.state, tokens, logits=emit))
        rows = self.model.step(inputs)
        return [
            sample(logits[0], job.settings, job.rng) if emit else None
            for (job, _, emit), logits in zip(entries, rows, strict=True)
        ]

    def _schedule(self) -> list[tuple[Job, list[int], bool]]:
        entries: list[tuple[Job, list[int], bool]] = []
        # Prefill bursts must leave one token for each active job.
        extra = self.token_budget - len(self.active)
        for job in self.active:
            remaining = len(job.prompt) - job.cursor
            if remaining:
                count = min(remaining, self.prefill_chunk, extra + 1)
                entries.append(
                    (
                        job,
                        job.prompt[job.cursor : job.cursor + count],
                        count == remaining,
                    )
                )
                extra -= count - 1
            else:
                assert job.pending is not None
                entries.append((job, [job.pending], True))
        self.active.rotate(-1)
        return entries

    def _deliver(
        self, entries: list[tuple[Job, list[int], bool]], sampled: list[int | None]
    ) -> None:
        for (job, tokens, _), token in zip(entries, sampled, strict=True):
            if job.cancelled:
                continue
            job.cursor = min(len(job.prompt), job.cursor + len(tokens))
            if token is None:
                continue
            job.generated += 1
            job.pending = token
            eos = token == self.model.eos and not job.settings.ignore_eos
            finish = (
                "stop" if eos else ("length" if job.generated == job.limit else None)
            )
            job.events.put_nowait(Result(None if eos else token, finish))
            if finish:
                job.state = None
                job.cancelled = True

    async def run(self) -> None:
        try:
            while not self.closing:
                self._admit()
                if not self.active:
                    self.wake.clear()
                    await self.wake.wait()
                    continue
                entries = self._schedule()
                try:
                    sampled = await asyncio.to_thread(self._step, entries)
                    self._deliver(entries, sampled)
                except Exception as error:
                    for job, _, _ in entries:
                        if not job.cancelled:
                            job.events.put_nowait(error)
                            job.state = None
                            job.cancelled = True
        finally:
            for job in (*self.active, *self.waiting):
                if not job.cancelled:
                    job.events.put_nowait(BusyError("scheduler shut down"))
                job.state = None
            self.active.clear()
            self.waiting.clear()
