# Results

Measured on the local Apple M5 Max, 18 CPU cores and 128 GiB unified memory,
running macOS 27.0.1. The model was the SHA-256-verified Qwen2.5-0.5B
checkpoint. Native runs used the C++ Release build, Accelerate with
`VECLIB_MAXIMUM_THREADS=8`, and Python 3.12. Results are specific to this
short workload and a shared workstation.

## Test suite

On the same Apple M5 Max (18 CPU cores, 128 GiB, macOS 27.0.1), the
CPU verification command `./scripts/verify.sh` passed both before and
after the second test pass. Both runs used the pinned Qwen checkpoint,
Accelerate, and Python 3.12. The second run also exercised the generated
tiny checkpoint and concurrent loopback HTTP streams. A clean checkout
of the second pass also passed after downloading the model and building
the extension from source.

| Suite | Before | After |
| --- | ---: | ---: |
| CTest / GoogleTest | 3 | 4 |
| pytest | 41 | 73 |
| Total | 44 | 77 |

The pytest totals count collected cases, including parameterized cases.
The decoder property test counts as one case and ran 32 generated cases
plus one explicit example. Line and branch coverage were not measured.
On the same Mac, Ubuntu 24.04 in Linux/arm64 Docker passed all 77 tests
with OpenBLAS and uv-managed CPython 3.12.15. That run built from a clean
source tree using the same test command and the pinned checkpoint. The
separate Docker CUDA compile check passed all four host C++ tests and
built the extension and Triton RMSNorm for SM80, SM89 and SM90.

## Native CPU

`./scripts/bench-local.sh` runs one warmup and three measured repetitions per
batch with 32 prompt tokens and nine sampled output tokens per sequence.
The table uses medians. Prefill includes the last-row vocabulary projection.
TTFT includes greedy selection of the first token. Decode counts the eight
subsequent tokens and includes their greedy selection and binding overhead.
Aggregate throughput sums tokens across the fixed cohort.

| Weights | Batch | Prefill tok/s | Decode tok/s | TTFT ms | KV pages MiB | Process peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1 | 402.1 | 40.6 | 79.7 | 1.125 | 2860.3 |
| FP32 | 8 | 676.6 | 99.7 | 379.0 | 9.0 | 2860.3 |
| FP32 | 32 | 815.9 | 235.7 | 1257.6 | 36.0 | 2860.3 |
| int8 group 64 | 1 | 141.9 | 10.3 | 225.6 | 1.125 | 2016.4 |
| int8 group 64 | 8 | 341.6 | 49.9 | 750.0 | 9.0 | 2016.4 |
| int8 group 64 | 32 | 424.1 | 159.9 | 2417.3 | 36.0 | 2016.4 |
| int4 group 64 | 1 | 67.8 | 2.3 | 472.0 | 1.125 | 1802.7 |
| int4 group 64 | 8 | 196.2 | 11.4 | 1305.2 | 9.0 | 1802.7 |
| int4 group 64 | 32 | 230.5 | 36.6 | 4444.7 | 36.0 | 1802.7 |

RSS is the cumulative process high-water mark sampled after each
cohort. It includes model loading, native allocations and Python.
The KV count comes from allocated pages and includes unused slots.
At batch 32, FP32 decode moved 5.8× as many tokens per second as batch 1,
while TTFT rose from 80 ms to 1.26 s. Group-64 int8 and int4 reduced weight
storage, but the CPU unpacking path gave only 0.68× and 0.16× the FP32
decode rate at batch 32, respectively.

## Quantization quality

Perplexity is the exponential of the mean token-level negative log
likelihood on [the fixed corpus](../benchmarks/corpus.txt), with 228
next-token targets across eight short documents. Each line starts with an
empty KV cache. This is a small regression workload.

| Weights | Weight storage MiB | Perplexity | Delta vs. FP32 |
| --- | ---: | ---: | ---: |
| FP32 | 1884.6 | 28.0044 | — |
| int8 group 64 | 500.8 | 28.0037 | −0.0007 |
| int4 group 64 | 265.3 | 43.8133 | +15.8089 |

Int8 kept perplexity effectively flat on this corpus while using about
27% of the FP32 weight storage. Int4 used about 14% and increased
perplexity by about 56%.

## Loopback HTTP and correctness

The loopback client sent the same prompt and output lengths as the
native run. It verified token counts from streaming usage. These are
separate FP32 runs that include server scheduling and HTTP handling.

| Concurrent requests | Prefill plus first text tok/s | Decode cohort tok/s | Median TTFT ms | Max TTFT ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 282.9 | 34.0 | 111.7 | 111.7 |
| 8 | 284.8 | 50.0 | 571.3 | 776.8 |
| 32 | 293.9 | 53.9 | 2607.2 | 4094.5 |

PyTorch 2.7.1 and Transformers 4.53.3 served as the FP32 oracle. Across
2,734,848 logits from mixed prefill and decode, the largest absolute
difference was 0.00025320. The largest per-slice mean absolute difference
was 0.00002515. Every evaluated row had the same greedy token.

Linux/arm64 Docker compiled the CUDA 12.8.93 C++ extension and Triton 3.5.1
RMSNorm for SM80, SM89 and SM90. The container ran the host C++ tests.

## llama.cpp on the same Mac

I converted the same checkpoint to F32 GGUF and ran llama.cpp b10488
on CPU. The client sent the same token IDs and verified 32 prompt
tokens and nine output tokens per request. The server ran with Accelerate
BLAS, eight CPU threads, F32 KV, memory mapping and thread polling
disabled, and prefix caching disabled. The client used the same warmup
and three measured repetitions per concurrency as the loopback native run.

| Concurrent requests | Prefill plus first text tok/s | Decode cohort tok/s | Median TTFT ms | Max TTFT ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 38.2 | 1.9 | 1570.4 | 1570.4 |
| 8 | 309.7 | 45.7 | 639.2 | 930.9 |
| 32 | 442.1 | 111.3 | 1764.2 | 1768.7 |

At concurrency 32, llama.cpp processed prompts 1.5× as fast and delivered
about 2.1× the HTTP decode throughput of this engine. Median TTFT also
favored llama.cpp at that concurrency, at 1.76 s versus 2.61 s. At
concurrency 1 the native engine was much faster than this specific
llama.cpp F32 CPU configuration. These rankings apply to the measured
local server settings and precision.

To reproduce the CPU comparator from the repository root:

```bash
./scripts/prepare-llama.sh cpu
build-llama-cpu/bin/llama-server --model models/qwen2.5-0.5b-f32.gguf \
  --port 8102 --n-gpu-layers 0 --ctx-size 8192 --parallel 32 \
  --threads 8 --threads-batch 8 --poll 0 --poll-batch 0 --no-mmap \
  --cache-ram 0 --cache-type-k f32 --cache-type-v f32
# In another terminal
PYTHONPATH=build:python .venv/bin/python -m bench_http --engine llama \
  --url http://127.0.0.1:8102 --prompt 32 --output 9
```

## GPU

CUDA runtime correctness, CUDA versus Triton timing, Nsight counters and
screenshots, GPU memory, same-GPU throughput and TTFT against llama.cpp
and vLLM, and rental cost are **not yet measured**.
See [NEXT_STEPS.md](NEXT_STEPS.md) for the exact commands.
