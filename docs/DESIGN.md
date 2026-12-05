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

A single worker owns the model and sequences. It merges bounded prefill chunks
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
