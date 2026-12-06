# Results

Measured on December 5, 2026, on an Apple M5 Max with 18 CPU cores and
128 GiB of unified memory, running macOS 27.0.1. The engine used the
SHA-256-verified Qwen2.5-0.5B checkpoint, a C++ Release build, Accelerate
with `VECLIB_MAXIMUM_THREADS=8`, and Python 3.12.14. This was a shared
workstation.

## Native CPU

`./scripts/bench-local.sh` runs one warmup and three measured repetitions
for each batch. Each sequence has 32 prompt tokens and nine sampled
output tokens. The table reports medians. Prefill includes the final
vocabulary projection. TTFT includes selection of the first token.
Decode counts the eight subsequent tokens, including greedy selection
and binding overhead. Throughput aggregates tokens across the cohort.

| Weights | Batch | Prefill tok/s | Decode tok/s | TTFT ms | KV pages MiB | Peak process RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1 | 414.0 | 51.5 | 77.4 | 1.125 | 2860.0 |
| FP32 | 8 | 619.3 | 87.4 | 414.0 | 9.000 | 2860.0 |
| FP32 | 32 | 667.5 | 253.7 | 1537.0 | 36.000 | 2860.0 |
| int8 group 64 | 1 | 143.3 | 8.6 | 223.3 | 1.125 | 2016.6 |
| int8 group 64 | 8 | 251.6 | 38.9 | 1018.0 | 9.000 | 2016.6 |
| int8 group 64 | 32 | 263.5 | 100.2 | 3888.6 | 36.000 | 2016.6 |
| int4 group 64 | 1 | 32.2 | 1.5 | 994.2 | 1.125 | 1802.5 |
| int4 group 64 | 8 | 240.4 | 13.9 | 1065.3 | 9.000 | 1802.5 |
| int4 group 64 | 32 | 333.6 | 49.5 | 3072.4 | 36.000 | 1802.5 |

RSS is the cumulative process high-water mark, including model loading,
native allocations, and Python. The KV measurement counts allocated
pages, including their unused slots. Batch 32 delivered 4.9× the
aggregate FP32 decode rate of batch 1, and TTFT rose from
77 ms to 1.54 s. At batch 32,
CPU unpacking left int8 at 0.40× and int4 at 0.20×
the FP32 decode rate.

## Quantization quality

Perplexity is the exponential of the mean next-token negative log
likelihood over 228 targets on
[the fixed eight-document corpus](../benchmarks/corpus.txt). Each
document starts with an empty KV cache.

| Weights | Weight storage MiB | Perplexity | Delta vs. FP32 |
| --- | ---: | ---: | ---: |
| FP32 | 1884.6 | 28.0044 | — |
| int8 group 64 | 500.8 | 28.0037 | -0.0007 |
| int4 group 64 | 265.3 | 43.8133 | +15.8089 |

Int8 held perplexity effectively flat on this corpus at 27%
of FP32 weight storage. Int4 used 14% and raised perplexity
by 56%.

## Loopback HTTP

The two FP32 servers received the same 32-token prompts and generated
nine tokens per request. The client verified counts from the responses.
Each concurrency used a warmup and three measured repetitions. The
prefill proxy uses separate one-output-token requests and ends at the
last first-text event in the cohort. Decode spans the earliest first
text through the latest last text across the cohort. Both include
transport and scheduling. The cells report medians of the runs, with
median and maximum TTFT computed inside each run.

| Server | Concurrent requests | Prefill plus first text tok/s | Decode cohort tok/s | Median TTFT ms | Max TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| This engine | 1 | 284.8 | 46.4 | 74.9 | 74.9 |
| This engine | 8 | 335.6 | 55.7 | 721.5 | 855.4 |
| This engine | 32 | 371.2 | 62.6 | 2079.6 | 3558.8 |
| llama.cpp | 1 | 12.0 | 0.6 | 2820.8 | 2820.8 |
| llama.cpp | 8 | 905.2 | 69.2 | 333.7 | 334.2 |
| llama.cpp | 32 | 791.0 | 120.3 | 1984.8 | 1988.0 |

At concurrency 32, llama.cpp delivered 1.9× this engine's HTTP decode
throughput. Median TTFT was 1.98 s for llama.cpp and 2.08 s for this
engine. At concurrency 1, this engine led in both measurements. The
rankings apply to the measured F32 server configurations and workload.

### llama.cpp on the same Mac

The comparator was llama.cpp build b12977 at commit `1579b025`, built
locally for CPU with Accelerate. It used an F32 GGUF converted from the
same checkpoint, eight compute threads, F32 KV, and disabled memory
mapping, thread polling and prefix caching. Run `./scripts/verify.sh`
once to install the HTTP benchmark client. Use the ports printed by
the two servers and run one server at a time.

```bash
./scripts/run.sh --port 0
# Or build and start the CPU comparison server
./scripts/prepare-llama.sh cpu
build-llama-cpu-b12977/bin/llama-server --model models/qwen2.5-0.5b-b12977-f32.gguf \
  --host 127.0.0.1 --port 0 --n-gpu-layers 0 --ctx-size 8192 --parallel 32 \
  --threads 8 --threads-batch 8 --poll 0 --poll-batch 0 --load-mode none \
  --cache-ram 0 --no-cache-prompt --cache-type-k f32 --cache-type-v f32
# In another terminal set PORT from the server log and choose native or llama
PYTHONPATH=build:python .venv/bin/python -m bench_http --engine native \
  --url "http://127.0.0.1:$PORT" --prompt 32 --output 9
```

## Correctness and build verification

PyTorch 2.13.0 and Transformers 5.26.0 supplied the FP32 oracle. Across
2,734,848 logits covering mixed prefill and decode, the largest absolute
difference was 0.00025320 and the largest per-slice mean absolute
difference was 0.00002515. Every evaluated row produced the same greedy
token.

| Verification | Result |
| --- | --- |
| macOS CPU suite | 5 GoogleTest and 87 pytest cases passed. |
| Fresh clone on macOS | The demo and the same CPU suite passed from `git clone`. |
| Linux arm64 Docker | All 5 host C++ tests passed. CUDA 12.8.93 and Triton 3.5.1 compiled for SM80, SM89 and SM90. |

The [NVIDIA runbook](NEXT_STEPS.md) covers the measurements that still
need hardware, including GPU correctness, CUDA/Triton timing, Nsight
counters and screenshots, same-GPU throughput, TTFT and memory for
llama.cpp and vLLM, and rental cost.
