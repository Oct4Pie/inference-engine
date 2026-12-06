"""Compare warm HTTP servers using identical token IDs and fixed concurrency."""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from bench_native import prompts
from tokenizers import Tokenizer


@dataclass(frozen=True)
class Sample:
    first: float
    last: float


def decode_cohort_rate(samples: list[Sample], output: int) -> float:
    seconds = max(item.last for item in samples) - min(item.first for item in samples)
    if seconds <= 0:
        raise RuntimeError("decode rate needs a nonzero interval")
    return len(samples) * (output - 1) / seconds


async def complete(
    client, kind: str, ids: list[int], output: int, model: str
) -> Sample:
    llama = kind == "llama"
    path = "/completion" if llama else "/v1/completions"
    params: dict[str, object] = {
        "prompt": ids,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
    }
    if llama:
        params.update(n_predict=output, cache_prompt=False, return_tokens=True)
    else:
        params.update(
            model=model, max_tokens=output, stream_options={"include_usage": True}
        )

    first = last = None
    counts = None
    done = False
    async with client.stream("POST", path, json=params) as response:
        if response.is_error:
            await response.aread()
            raise RuntimeError(f"{kind}: HTTP {response.status_code} {response.text}")
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            message = json.loads(data)
            if message.get("error"):
                raise RuntimeError(message["error"])
            if llama:
                has_output = bool(message.get("content"))
                if "timings" in message:
                    engine_timing = message["timings"]
                    counts = (engine_timing["prompt_n"], engine_timing["predicted_n"])
            else:
                has_output = any(choice.get("text") for choice in message["choices"])
                usage = message.get("usage")
                if usage:
                    counts = usage["prompt_tokens"], usage["completion_tokens"]
            if has_output:
                last = time.perf_counter()
                if first is None:
                    first = last
    if not llama and not done:
        raise RuntimeError(f"{kind}: response ended before [DONE]")
    if counts != (len(ids), output):
        raise RuntimeError(f"{kind}: expected {len(ids)}/{output} tokens, got {counts}")
    if first is None or last is None:
        raise RuntimeError(f"{kind}: response contained no visible text")
    return Sample(first, last)


async def cohort(
    client: httpx.AsyncClient,
    kind: str,
    ids: list[list[int]],
    output: int,
    model: str,
) -> tuple[float, list[Sample]]:
    begin = time.perf_counter()
    readings = await asyncio.gather(
        *(complete(client, kind, row, output, model) for row in ids)
    )
    return begin, readings


async def benchmark(args: argparse.Namespace) -> None:
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    config = httpx.Limits(
        max_connections=max(args.batch), max_keepalive_connections=max(args.batch)
    )
    async with httpx.AsyncClient(
        base_url=args.url, limits=config, timeout=args.timeout, trust_env=False
    ) as client:
        for batch in args.batch:
            ids = prompts(tokenizer, batch, args.prompt)
            await cohort(client, args.engine, ids, args.output, args.model)
            runs = []
            for _ in range(args.repeats):
                # A one-token request provides a comparable prefill-plus-first-sample proxy.
                begin, prefill = await cohort(client, args.engine, ids, 1, args.model)
                prefill_seconds = max(item.first for item in prefill) - begin
                begin, decode = await cohort(
                    client, args.engine, ids, args.output, args.model
                )
                runs.append(
                    {
                        "prefill_plus_first_tok_s": batch
                        * args.prompt
                        / prefill_seconds,
                        "decode_cohort_tok_s": decode_cohort_rate(decode, args.output),
                        "ttft_p50_ms": 1000
                        * statistics.median(item.first - begin for item in decode),
                        "ttft_max_ms": 1000
                        * (max(item.first for item in decode) - begin),
                    }
                )
            print(
                json.dumps(
                    {
                        "engine": args.engine,
                        "concurrency": batch,
                        "prompt_tokens": args.prompt,
                        "output_tokens": args.output,
                        "raw_runs": runs,
                        **{
                            key: statistics.median(run[key] for run in runs)
                            for key in runs[0]
                        },
                    }
                ),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["native", "llama", "vllm"], required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="qwen2.5-0.5b")
    parser.add_argument("--model-dir", type=Path, default=Path("models/qwen2.5-0.5b"))
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--prompt", type=int, default=64)
    parser.add_argument("--output", type=int, default=33)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if min(args.batch) < 1 or args.prompt < 4 or args.output < 2 or args.repeats < 1:
        parser.error(
            "positive sizes required, with at least four prompt and two output tokens"
        )
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
