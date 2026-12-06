# Qwen inference engine

Run and serve the public Qwen2.5-0.5B language model locally with a C++20 decoder. The project gives inference and ML systems engineers a small codebase for examining KV paging, quantization, and continuous batching.

![Terminal recording of the running Qwen server reporting readiness and completing “The capital of France is” with “Paris”](docs/media/qwen-loopback.gif)

## Run and test

Install `uv`, Git, curl, make, and a C++20 compiler. On macOS, the Xcode command-line tools supply the compiler. On Linux, install the OpenBLAS development headers too. Both commands fetch the checksum-pinned public model and build with the locked tools.

```bash
./scripts/run.sh --port 0  # Serve on a free loopback port printed at startup
./scripts/verify.sh       # Run the same CPU suite as CI
```

The API accepts `POST /v1/completions` with a text prompt or token IDs and streams SSE when you set `"stream": true`. It is a local, unauthenticated server.

## Architecture

A Python HTTP server and the Hugging Face tokenizer feed a continuous-batch scheduler. The C++ decoder loads SafeTensors, keeps each sequence's KV cache in pages, and runs projections through Accelerate, OpenBLAS, or cuBLAS. The repo contains custom CUDA attention and normalization kernels and a Triton RMSNorm implementation. [Design](docs/DESIGN.md)

## Measured on Apple M5 Max

- **51.5 tok/s** at batch 1 and **253.7 tok/s** at batch 32 for native FP32 decode.
- **27% of FP32 weight storage** for int8 with nearly identical perplexity on the 228-target corpus.
- **62.6 tok/s** over HTTP at concurrency 32, compared with **120.3 tok/s** for llama.cpp.

[Results and benchmark setup](docs/RESULTS.md)

## How this was built

AI coding agents built the engine. Verification included a senior code review, GoogleTest, independent PyTorch and Hugging Face comparisons, real HTTP tests, dependency audits, a fresh-clone run, local benchmarks, and a Docker CUDA/Triton compile check. [Review guide](docs/REVIEW_GUIDE.md) · [NVIDIA measurement runbook](docs/NEXT_STEPS.md)

**Prior work** · [MTPLX upstream](https://github.com/youssofal/MTPLX) and [Qwen3.5-0.8B MLX lab notes](docs/REVIEW_GUIDE.md#prior-work)
