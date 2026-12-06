# Qwen inference engine

A C++20 decoder and local HTTP server for Qwen2.5-0.5B.

The engine is small enough to trace a request from tokenization through continuous batching and decode. It gives you a place to compare attention algorithms and see what packed weights save in memory and cost in CPU time. [Design](docs/DESIGN.md) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B) · [MTPLX](https://github.com/youssofal/MTPLX)

![A loopback completion for “The capital of France is”](docs/media/qwen-loopback.gif)

## Quick start

Install `uv`, Git, curl, make, and a C++20 compiler. Use the Xcode command-line tools on macOS and install OpenBLAS development headers on Linux. The runners install the locked Python tools and download the checksum-pinned public model.

```bash
./scripts/run.sh --port 0
./scripts/verify.sh
```

Set `PORT` to the loopback port printed by the server.

```bash
curl -fsSN "http://127.0.0.1:$PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"stream":true}'
```

Keep the unauthenticated server on loopback. See [CUDA setup](docs/CUDA.md) for an NVIDIA host.

## Results

Native FP32 decode reached 51.5 tok/s at batch 1 and 253.7 tok/s at batch 32 on an Apple M5 Max. Group-64 int8 used 27% of the FP32 weight storage with nearly identical perplexity on 228 targets, but decoded more slowly. Over loopback at concurrency 1, this engine decoded at 0.77× llama.cpp's rate on 256-token outputs. See [benchmarks](docs/RESULTS.md).

## How it was built

AI coding agents wrote the engine. Verification used code review, independent PyTorch and Hugging Face references, and real HTTP requests. CPU tests ran from a fresh clone, and CUDA and Triton compiled in Linux arm64 Docker.

## License

This repository has no license file. The model and dependencies have their own terms.
