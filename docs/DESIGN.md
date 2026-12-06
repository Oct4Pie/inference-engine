# Design

```mermaid
flowchart LR
    Client --> HTTP[FastAPI and tokenizer]
    HTTP --> Scheduler[Continuous batch scheduler]
    Scheduler --> Decoder[C++ decoder]
    Weights[SafeTensors] --> Decoder
    Decoder <--> KV[Per-sequence host KV pages]
    Decoder --> CPU[Accelerate or OpenBLAS]
    Decoder <--> CUDA[cuBLAS and CUDA kernels]
```

## Decisions

- Implement Qwen2 directly. A graph interpreter would hide split-half RoPE, tied embeddings and the seven-to-one query-to-KV head mapping.
- Flatten ragged batches so projections skip padding. One worker admits requests between steps and reserves a token per active job so whole-prompt prefill cannot stall decode. A model lock serializes direct calls.
- Store pages in per-sequence vectors for local ownership and rollback. vLLM-style shared block tables would need shared ownership. Each layer gathers a contiguous K/V prefix per sequence, then slices it at each query's causal boundary.
- Keep FP32 activations for comparison with the oracle. Int8 and int4 store symmetric weights with scales per row group. CPU BLAS uses a dequantization tile. CUDA unpacks inside the dot product.
- Keep naive and online attention to expose score storage that vendor FlashAttention would hide. CUDA stages up to 16 K/V tokens across four warps.
- Keep host-owned state across backends. GPU-resident state would change the cache and model interfaces. Projection weights stay on device after upload, but intermediates and gathered KV make host round trips. Attention launches once per query.

## State and serving

Steps commit lengths after logits are ready. Failure drops newly allocated pages. Retry overwrites tentative slots. Native exceptions after a KV write remain untested. Intermediate prefill chunks skip the vocabulary projection. The last prompt row yields the first output token.

The loader handles one F32 or BF16 SafeTensors file for the tested Qwen2 configuration. The API accepts text or token IDs with SSE and optional usage. Sampling takes `temperature`, `top_p` and `seed`. Greedy is the default. Use `--format int4 --group 64` for packed weights.

Limits cover 2 MiB request bodies, 512 output tokens, model context, and separate active and waiting queues. Disconnects and shutdown release state after the in-flight step. Failures reach clients and local logs. Uvicorn logs access and `/health` reports readiness.

Use trusted loopback clients. Accounts, authorization, TLS, retry idempotency, service-wide metrics, a global KV budget and shared prefixes are absent. Sustained load, process-kill timing and the full 32,768-token context are unmeasured.
