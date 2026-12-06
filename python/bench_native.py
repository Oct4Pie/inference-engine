"""Measure fixed-cohort native prefill/decode and teacher-forced perplexity."""

import argparse
import json
import math
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from _engine import Input, Model
from tokenizers import Tokenizer


def prompts(tokenizer: Tokenizer, count: int, length: int) -> list[list[int]]:
    text = (
        "The observatory recorded the night sky, and the team compared notes after sunrise. "
        "Each observation included a time, location, instrument setting, and uncertainty. "
    )
    return [
        tokenizer.encode(f"Observation {i:04d}. " + text * length).ids[:length]
        for i in range(count)
    ]


def run_cohort(model: Model, ids: list[list[int]], output: int) -> dict[str, float]:
    states = [model.sequence() for _ in ids]
    jobs = [Input(state, tokens) for state, tokens in zip(states, ids, strict=True)]
    begin = time.perf_counter()
    logits = model.step(jobs)
    prefetched = time.perf_counter()
    next_tokens = [int(row[0].argmax()) for row in logits]
    first_sample = time.perf_counter()
    for _ in range(output - 1):
        logits = model.step(
            [
                Input(state, [token])
                for state, token in zip(states, next_tokens, strict=True)
            ]
        )
        next_tokens = [int(row[0].argmax()) for row in logits]
    end = time.perf_counter()
    return {
        "prefill_tok_s": sum(map(len, ids)) / (prefetched - begin),
        "decode_tok_s": len(ids) * (output - 1) / (end - first_sample),
        "ttft_ms": 1000 * (first_sample - begin),
        "kv_mib": sum(state.bytes for state in states) / 1024**2,
    }


def perplexity(model: Model, tokenizer: Tokenizer, corpus: Path) -> tuple[float, int]:
    nll, count = 0.0, 0
    for document in corpus.read_text(encoding="utf-8").splitlines():
        ids = tokenizer.encode(document).ids
        if len(ids) < 2:
            continue
        logits = model.step([Input(model.sequence(), ids[:-1], all_logits=True)])[0]
        logits = logits.astype(np.float64)
        peaks = logits.max(axis=1)
        logsumexp = peaks + np.log(np.exp(logits - peaks[:, None]).sum(axis=1))
        nll += float((logsumexp - logits[np.arange(len(ids) - 1), ids[1:]]).sum())
        count += len(ids) - 1
    if not count:
        raise ValueError("the corpus has no next-token targets")
    return math.exp(nll / count), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/qwen2.5-0.5b"))
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--format", choices=["fp32", "int8", "int4"], default="fp32")
    parser.add_argument("--attention", choices=["naive", "tiled"], default="tiled")
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--prompt", type=int, default=32)
    parser.add_argument("--output", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    if min(args.batch) < 1 or args.output < 2 or min(args.prompt, args.repeats) < 1:
        parser.error("positive sizes required, output must be at least two")
    model = Model(
        str(args.model_dir),
        args.backend,
        args.format,
        args.group,
        tiled=args.attention == "tiled",
    )
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    result: dict[str, object] = {
        "machine": platform.platform(),
        "backend": args.backend,
        "format": args.format,
        "group": args.group,
        "attention": args.attention,
        "weight_mib": model.weight_bytes / 1024**2,
        "prompt_tokens": args.prompt,
        "output_tokens": args.output,
        "repeats": args.repeats,
    }
    rows = []
    for batch in args.batch:
        ids = prompts(tokenizer, batch, args.prompt)
        run_cohort(model, ids, min(args.output, 3))
        runs = [run_cohort(model, ids, args.output) for _ in range(args.repeats)]
        rows.append(
            {
                "batch": batch,
                **{key: statistics.median(run[key] for run in runs) for key in runs[0]},
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024)
                / 1024**2,
                "runs": runs,
            }
        )
    result["rows"] = rows
    if args.corpus:
        result["perplexity"], result["corpus_targets"] = perplexity(
            model, tokenizer, args.corpus
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
