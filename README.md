# Qwen inference engine

A C++20 decoder and local HTTP server for Qwen2.5-0.5B. The server streams tokens and batches active requests at each decode step.

![A loopback completion for “The capital of France is”](docs/media/qwen-loopback.gif)

## Quick start

Install `uv`, Git, curl, make, and a C++20 compiler. Use the Xcode command-line tools on macOS and install OpenBLAS development headers on Linux. The runners install the locked Python tools and download the checksum-pinned public model.

```bash
./scripts/run.sh --port 0
./scripts/verify.sh
```

In another terminal, set `PORT` to the loopback port printed by the server.

```bash
curl -fsSN "http://127.0.0.1:$PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"stream":true}'
```

Keep the unauthenticated server on loopback. See [CUDA setup](docs/CUDA.md) for an NVIDIA host.

On an Apple M5 Max, native FP32 decode reached 51.5 tok/s at batch 1 and 253.7 tok/s at batch 32. In the single-client HTTP test, it ran at 0.77× llama.cpp's decode rate. [Benchmarks](docs/RESULTS.md)

[Design](docs/DESIGN.md) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B) · [MIT](LICENSE)

AI coding tools helped write the engine. The tests compare CPU output with PyTorch and Hugging Face references. The CUDA and Triton paths have compiled and still need a run on NVIDIA hardware.
