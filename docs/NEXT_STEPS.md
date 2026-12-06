# Next steps

## Run CUDA correctness on one NVIDIA machine

CUDA and Triton runtime correctness, GPU throughput and memory, the
vLLM comparison, and Nsight traces are **not yet measured**. The
Apple Silicon machine compiled the CUDA extension and Triton kernel in
Linux/arm64 Docker without a GPU. Use an existing, exclusive Linux NVIDIA
host with the CUDA 12.8 toolkit, driver, Docker NVIDIA container runtime,
`uv`, Git, C++20 compiler and OpenBLAS headers. Use the same physical GPU for
all three servers.

From the checkout on that host:

```bash
mkdir -p artifacts
nvidia-smi -q > artifacts/nvidia-smi.txt
nvcc --version > artifacts/nvcc.txt
arch=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d '. ')
CUDA_VISIBLE_DEVICES=0 IE_BUILD_DIR=build-gpu IE_TEST_BACKEND=cuda \
  ./scripts/verify.sh -DIE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"

uv venv --python 3.12 build-gpu/triton-venv
uv pip install --python build-gpu/triton-venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0
build-gpu/triton-venv/bin/python -c 'import torch, triton; print(torch.__version__, triton.__version__)' \
  | tee artifacts/rms-environment.txt
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=build-gpu:python \
  build-gpu/triton-venv/bin/python -m triton_rms | tee artifacts/rms-cuda-vs-triton.jsonl
```

The operator and checkpoint tests compare CUDA to a CPU PyTorch oracle.
The Triton comparison uses the same resident input, output and weight
layout for both kernels, then uses CUDA graph timing to reduce Python
launch overhead. It checks both outputs against PyTorch before timing. The
CUDA-enabled PyTorch wheel supplies its compatible Triton version. The
offline compile job uses a separate pinned Triton compiler.

## GPU baselines and profiling

First measure the native engine directly with each weight format. Use
the same corpus for accuracy. Repeat FP32 with naive attention to isolate
the kernel-selection change. Group sizes can be swept in the same harness.

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=build-gpu:python
for precision in fp32 int8 int4; do
  .venv/bin/python -m bench_native --backend cuda --format "$precision" \
    --prompt 64 --output 33 --corpus benchmarks/corpus.txt \
    > "artifacts/gpu-${precision}.json"
done
.venv/bin/python -m bench_native --backend cuda --attention naive \
  --prompt 64 --output 33 > artifacts/gpu-naive-fp32.json
for group in 32 128; do
  .venv/bin/python -m bench_native --backend cuda --format int4 --group "$group" \
    --prompt 64 --output 33 --corpus benchmarks/corpus.txt \
    > "artifacts/gpu-int4-g${group}.json"
done
```

Capture separate timelines for prefill-heavy and decode-heavy workloads.
Capture the transfer lanes and kernel summary in Nsight Systems and
the occupancy, throughput and shared-memory sections in Nsight Compute.

```bash
nsys profile --trace cuda,cublas,osrt --force-overwrite=true -o artifacts/prefill \
  .venv/bin/python -m bench_native --backend cuda --batch 1 --prompt 256 --output 2 --repeats 1
nsys profile --trace cuda,cublas,osrt --force-overwrite=true -o artifacts/decode \
  .venv/bin/python -m bench_native --backend cuda --batch 1 --prompt 8 --output 65 --repeats 1
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum artifacts/decode.nsys-rep \
  > artifacts/decode-summary.txt
ncu --target-processes all --section SpeedOfLight --section Occupancy \
  --section MemoryWorkloadAnalysis --kernel-name 'regex:attention_tiled|rms_norm|quant_linear' \
  --launch-skip 12 --launch-count 18 -f -o artifacts/kernels \
  .venv/bin/python -m bench_native --backend cuda --format int4 \
    --batch 1 --prompt 32 --output 3 --repeats 1
```

Open `.nsys-rep` and `.ncu-rep` in the Nsight GUIs. Save screenshots of
the prefill/decode timeline and the kernel tables in `artifacts/`. Compare
the measured DRAM bytes, achieved compute rate, occupancy and shared
memory conflicts against the per-layer intensity calculation in the
[review guide](REVIEW_GUIDE.md). The host staging path can dominate even
if a kernel is faster in isolation.

## Same-GPU HTTP comparison

Use greedy sampling, token IDs from the same checkpoint tokenizer, no
prefix caching, and matching concurrency. The client verifies token
counts. Run **one** of the following servers at a time and stop it before
starting the next one. The native engine uses FP32. The two comparison
servers are configured for BF16 weights. Report that precision difference
and the competing runtimes' KV allocation policies with the results.

Native:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=build-gpu:python .venv/bin/python -m server \
  --backend cuda --max-batch 32 --token-budget 128 --prefill-chunk 32 --port 8000
```

llama.cpp:

```bash
./scripts/prepare-llama.sh cuda
CUDA_VISIBLE_DEVICES=0 build-llama-cuda-b12977/bin/llama-server \
  --model models/qwen2.5-0.5b-b12977-bf16.gguf --port 8000 --n-gpu-layers 99 \
  --host 127.0.0.1 --ctx-size 8192 --parallel 32 --cache-ram 0 --cache-type-k bf16 --cache-type-v bf16
```

vLLM:

```bash
docker run --rm --gpus device=0 -p 127.0.0.1:8000:8000 \
  -v "$PWD/models:/models:ro" -e HF_HUB_OFFLINE=1 --ipc=host \
  vllm/vllm-openai:v0.10.2 --model /models/qwen2.5-0.5b \
  --served-model-name qwen2.5-0.5b --dtype bfloat16 --max-model-len 256 \
  --max-num-seqs 32 --max-num-batched-tokens 128 --enable-chunked-prefill \
  --no-enable-prefix-caching
```

In a separate terminal set `engine` to `native`, `llama`, or `vllm`
for the running server, then use the same command for each. Capture GPU
memory before startup separately to establish the device baseline.
The per-concurrency CSV includes the serving runtime's reserved memory
and is a sampled peak, so note the polling interval and use an otherwise
idle GPU. Capture process-level reservations as supporting evidence.

```bash
export PYTHONPATH=build-gpu:python
engine=native
for batch in 1 8 32; do
  nvidia-smi -i 0 --query-gpu=timestamp,memory.used \
    --format=csv,noheader,nounits --loop-ms=200 \
    > "artifacts/${engine}-b${batch}-device-mib.csv" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  .venv/bin/python -m bench_http --engine "$engine" --url http://127.0.0.1:8000 \
    --batch "$batch" --prompt 64 --output 33 \
    | tee "artifacts/${engine}-b${batch}-http.jsonl"
  nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv \
    > "artifacts/${engine}-b${batch}-process-mib.csv"
  kill "$sampler"
  wait "$sampler" 2>/dev/null || true
  trap - EXIT
done
```

For HTTP, the prefill proxy is aggregate prompt tokens divided by
the cohort time through the last first-text event on a one-token request.
The decode rate uses the cohort span from earliest first text through
latest last text. These include transport and scheduling. Keep them
separate from direct model timings. For llama.cpp the raw `/completion`
response also has prompt and generation timings. For vLLM grab
`curl -fsS http://127.0.0.1:8000/metrics` before and after each cohort
and record the request prefill and decode histograms. Publish the common
HTTP figures alongside whichever engine-native measurements are available.

No GPU rental was made. If the owner later authorizes a rental, record
the provider, exact GPU SKU, posted hourly rate, billed duration and
actual total from the receipt alongside the machine metadata. Rental
cost is **not yet measured**.

[vLLM 0.10.2 completion API](https://docs.vllm.ai/en/v0.10.2/serving/openai_compatible_server.html)

## Public links for prior work

Add the owner's public MTPLX commit URLs and the public Qwen3.5-0.8B MLX
lab URL to [Prior work](REVIEW_GUIDE.md#prior-work) when available. The
local lab checkout is `../qwen35-08b-lab`.
