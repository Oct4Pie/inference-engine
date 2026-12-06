# Design

Run the public Qwen2.5-0.5B checkpoint end to end in a C++20 decoder. The
same model and request scheduler drive CPU and CUDA so their behavior can be
compared on identical token IDs. Apple Accelerate or system BLAS supplies the
CPU matrix multiply. CUDA uses cuBLAS for dense projections and custom
kernels for the attention and normalization work. Python supplies the upstream
tokenizer, HTTP transport, and independent PyTorch reference.

```mermaid
flowchart LR
    HF[Qwen SafeTensors] --> Loader[C++ checkpoint loader]
    Client[HTTP client] --> HTTP[FastAPI and Hugging Face tokenizer]
    HTTP --> Scheduler[Continuous batch scheduler]
    Scheduler --> Decoder[C++ decoder via pybind11]
    Loader --> Decoder
    Decoder --> KV[Per-sequence paged KV cache]
    Decoder --> CPU[BLAS and CPU operators]
    Decoder --> GPU[cuBLAS and custom CUDA operators]
    Torch[PyTorch reference] --> Tests[Operator and logits tests]
    Decoder --> Tests
```

## Decoder and state

Flatten the new tokens from multiple requests into a row-major matrix. Run
projections over these rows together. Append K/V in token order and compute
attention against each row's own causal prefix. Return only the last logit row
of each request during generation. Tests and perplexity evaluation can ask for
every row. A sequence owns its pages and returns their memory when the request
ends. Page addressing uses integer division and remainder, and a page contains
all layers for a contiguous run of token positions.

A single worker owns decode state. The public native binding also serializes
calls into each model, so direct callers can safely share one model. The worker
merges bounded prefill chunks
with one pending decode token per active sequence and admits queued requests at
step boundaries. This makes new admissions and cancellation possible without
running the same model concurrently. The first generated token comes from
prefill. Later tokens require one decode step each.

## Decisions

- Start with Qwen2.5 rather than a general graph interpreter. QKV biases,
  tied embeddings, split-half RoPE and grouped-query mapping are model-specific
  and covered by the reference tests.
- Use FP32 activations throughout. Quantization stores symmetric signed int8
  or nibble-packed signed int4 weights, with a float scale per row group.
  Runtime dequantization is part of the measured cost.
- Keep KV page ownership on the host for both backends. CUDA stages the
  required prefixes and returns operator results to the host. Persistent CUDA
  weights avoid transferring a dense projection on every step, but
  intermediate copies make this a correctness-oriented CUDA baseline.
- Use explicit naive and online tiled attention paths to make the difference in
  score storage independently testable. A vendor FlashAttention dependency
  would hide the algorithm this project is intended to demonstrate.
- Use local downloads and an opt-in CUDA build. The standard CI job can test a
  real checkpoint without secrets or a GPU.

## Operator and API contracts

`Model::step` accepts distinct persistent sequences, a non-empty token list
per sequence and a choice of all, last or zero logit rows. It commits the
new lengths only after each layer and the requested logit projections
finish. The Python binding releases the GIL around native inference.
A scheduler step can contain prefill and decode rows together. Even
when a prompt is chunked, it is evaluated at its original absolute
positions. There is no padding work between requests.

The CPU baseline uses SGEMV for one row and SGEMM for multiple rows.
Its online attention consumes one score at a time. CUDA uses separate
QK, softmax and PV launches in the naive path. The tiled path uses four
warps and stages up to 16 K/V tokens in shared memory, carrying only the
running maximum, denominator, and output across tiles. Weight buffers
are populated lazily on their first CUDA use. RoPE computes its
trigonometric phase in FP64 and rotates its FP32 activations.

The loopback server accepts UTF-8 text and raw token IDs through
`/v1/completions`. The HTTP body is limited to 2 MiB before JSON parsing.
The model context limits the combined prompt and generation length, and
the API caps generation at 512 tokens. Streaming uses the tokenizer's
incremental byte decoder and publishes usage when requested. Both active
and waiting jobs have separate limits. Cancellation is tied to the HTTP
response lifetime and frees the sequence's pages once in-flight work
returns. A closed server stops admitting jobs and settles queued callers.

The default launcher uses a checksum-verified local checkpoint. Run the
unauthenticated listener on loopback for trusted clients.

To try streamed completions, use the port printed by
`./scripts/run.sh --port 0` as `PORT`.

```bash
curl -fsSN "http://127.0.0.1:$PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"stream":true,"stream_options":{"include_usage":true}}'
```

Successful streams end with a finish reason, an optional usage event,
and `[DONE]`. For greedy decoding leave `temperature` at its default
of zero. Use `temperature`, `top_p` and `seed` for repeatable sampling.
Try group-64 packed weights with `./scripts/run.sh --format int4 --group 64`.
