# Results

Apple M5 Max, 18 CPU cores, 128 GiB unified memory, macOS 27.0.1, shared workstation. Qwen2.5-0.5B, C++ Release, Accelerate with eight threads, Python 3.12.14.

## Native CPU

December 5, 2026. Run `./scripts/bench-local.sh` after verification. Medians of three runs after warmup, 32 prompt tokens and nine output tokens per sequence. Prefill includes the final vocabulary projection. TTFT includes the first sample. Decode counts the next eight tokens, including selection and binding overhead.

| Weights | Batch | Prefill tok/s | Decode tok/s | TTFT ms | KV MiB | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1 | 414.0 | 51.5 | 77.4 | 1.125 | 2860.0 |
| FP32 | 8 | 619.3 | 87.4 | 414.0 | 9.000 | 2860.0 |
| FP32 | 32 | 667.5 | 253.7 | 1537.0 | 36.000 | 2860.0 |
| int8 g64 | 1 | 143.3 | 8.6 | 223.3 | 1.125 | 2016.6 |
| int8 g64 | 8 | 251.6 | 38.9 | 1018.0 | 9.000 | 2016.6 |
| int8 g64 | 32 | 263.5 | 100.2 | 3888.6 | 36.000 | 2016.6 |
| int4 g64 | 1 | 32.2 | 1.5 | 994.2 | 1.125 | 1802.5 |
| int4 g64 | 8 | 240.4 | 13.9 | 1065.3 | 9.000 | 1802.5 |
| int4 g64 | 32 | 333.6 | 49.5 | 3072.4 | 36.000 | 1802.5 |

KV counts allocated pages including spare slots. RSS is the process high-water mark, including loading. Batch 32 raised aggregate FP32 decode 4.9× and TTFT from 77 ms to 1.54 s. At batch 32, unpacking left int8 at 0.40× and int4 at 0.20× FP32 throughput.

## Quantization quality

228 next-token targets across [eight documents](../benchmarks/corpus.txt), each starting with an empty KV cache.

| Weights | Storage MiB | Perplexity | Delta vs. FP32 |
| --- | ---: | ---: | ---: |
| FP32 | 1884.6 | 28.0044 | |
| int8 g64 | 500.8 | 28.0037 | -0.0007 |
| int4 g64 | 265.3 | 43.8133 | +15.8089 |

Int8 used 27% of FP32 weight storage. Int4 used 14% and raised perplexity 56% on this corpus.

## Loopback HTTP

Same 32 prompt tokens, FP32 weights and KV, one warmup and three measured runs per row. The client verified response token counts. Prefill uses separate one-output-token requests and times through the last first-text event. Decode spans earliest first text to latest last text across the cohort. Both include scheduling and transport.

| Server | Concurrency | Output tokens | Prefill tok/s | Decode tok/s | Median TTFT ms | Max TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| This engine | 1 | 9 | 284.8 | 46.4 | 74.9 | 74.9 |
| This engine | 8 | 9 | 335.6 | 55.7 | 721.5 | 855.4 |
| llama.cpp | 8 | 9 | 905.2 | 69.2 | 333.7 | 334.2 |
| This engine | 32 | 9 | 371.2 | 62.6 | 2079.6 | 3558.8 |
| llama.cpp | 32 | 9 | 791.0 | 120.3 | 1984.8 | 1988.0 |
| This engine | 1 | 256 | 663.5 | 68.5 | 46.3 | 46.3 |
| llama.cpp | 1 | 256 | 552.7 | 89.4 | 56.7 | 56.7 |

The earlier llama.cpp concurrency-1 run was invalid. The 256-token rerun on December 6 put this engine at 0.77× llama.cpp's median decode rate. The nine-token cohorts at concurrency 8 and 32 are historical measurements from December 5. At 32, llama.cpp delivered 1.9× this engine's decode rate, with median TTFT of 1.98 s and 2.08 s respectively. The short llama.cpp runs varied widely.

Run each server separately. The comparator is b12977 (`1579b025`), with F32 GGUF converted from the same checkpoint. The long run uses a 16,384-token total context so each of 32 slots can fit the 32-token prompt and 256-token output.

```bash
./scripts/run.sh --port 0
# For the llama.cpp run, stop the native server first.
./scripts/prepare-llama.sh cpu
build-llama-cpu-b12977/bin/llama-server --model models/qwen2.5-0.5b-b12977-f32.gguf \
  --host 127.0.0.1 --port 0 --n-gpu-layers 0 --ctx-size 16384 --parallel 32 \
  --threads 8 --threads-batch 8 --poll 0 --poll-batch 0 --load-mode none \
  --cache-ram 0 --no-cache-prompt --cache-type-k f32 --cache-type-v f32
```

After `./scripts/verify.sh` installs the client, set `PORT` from the server log and `engine` to `native` or `llama`. The original short runs used `--batch 1 8 32 --output 9` and an 8192-token llama.cpp context.

```bash
PYTHONPATH=build:python .venv/bin/python -m bench_http --engine "$engine" \
  --url "http://127.0.0.1:$PORT" --batch 1 --prompt 32 --output 256
```

## Checks

- PyTorch 2.13.0 and Transformers 5.26.0 matched every greedy token across 2,734,848 logits. Maximum absolute difference was 0.00025320. Largest per-slice mean absolute difference was 0.00002515. Test limits are 0.002 and 0.0002, respectively.
- macOS CPU and fresh clone passed 5 GoogleTest and 87 pytest cases. The demo also ran from the clone.
- Linux arm64 Docker passed 5 host C++ tests. CUDA 12.8.93 and Triton 3.5.1 compiled for SM80, SM89 and SM90. Device execution and same-GPU benchmarks remain open. [CUDA setup](CUDA.md)
