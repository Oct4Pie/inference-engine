# Qwen inference engine

A C++20 inference engine for the public Qwen2.5-0.5B base checkpoint. It
loads SafeTensors, runs the decoder, keeps a paged KV cache per sequence,
and serves streaming text completions with continuous batching. The CPU
backend uses Accelerate or OpenBLAS. The CUDA backend uses cuBLAS and
custom kernels, with a device-resident Triton RMSNorm comparison.

## Run it

On macOS, install the Xcode command-line tools and `uv`. On Linux, also
install a C++20 compiler, Git and OpenBLAS headers. From the repository root:

```bash
./scripts/run.sh
```

The first run downloads and checks the pinned public checkpoint (~950 MiB
including its tokenizer), builds the extension and starts the server on
`127.0.0.1:8000`. In another terminal:

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b","prompt":"The capital of France is","max_tokens":12}'

curl -sSN http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":12,"stream":true}'
```

Send one text prompt or one list of token IDs per request. Greedy sampling
is the default. Set `temperature`, `top_p` and `seed` for seeded sampling.
The server supports EOS and length finishes, SSE with `[DONE]`, optional
streaming usage, `/v1/models` and `/health`. It serves base-model text
continuations. Use `./scripts/run.sh --format int4 --group 64` to try
packed CPU weights. This local server has no authentication.

## Verify and benchmark

Run the full CPU suite from a fresh clone with the same command used by
CI. It installs the locked Python dependencies, verifies the public
checkpoint and starts and stops its own loopback test server.

```bash
./scripts/verify.sh
```

The benchmark and Docker CUDA compile check are separate commands.

```bash
./scripts/bench-local.sh
./scripts/cuda-compile.sh
```

AI coding agents built this project. Verification uses GoogleTest,
independent PyTorch/Hugging Face comparisons, generated decoder state cases,
scheduler and HTTP tests,
lint, type checks, and a Linux/arm64 Docker build of the CUDA extension
and Triton kernel. The Apple Silicon CPU path was tested with the full
checkpoint. CUDA and Triton device runs require NVIDIA hardware.

Start the review with the [design](docs/DESIGN.md), then follow the
[review guide](docs/REVIEW_GUIDE.md). The [measured results](docs/RESULTS.md)
describe the workload and observed trade-offs. The
[GPU runbook](docs/NEXT_STEPS.md) has correctness, profiling and
cross-runtime benchmark commands.

## Prior work

- [MTPLX upstream](https://github.com/youssofal/MTPLX) uses Apple Silicon for
  inference and speculative decoding. The owner's individual commit links
  weren't available in this workspace.
- [Qwen3.5-0.8B MLX Lab](../qwen35-08b-lab/README.md) is the local
  Apple Silicon training and evaluation workspace.

[Checkpoint and model license](https://huggingface.co/Qwen/Qwen2.5-0.5B)
