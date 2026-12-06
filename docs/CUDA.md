# CUDA on Linux

Use one idle NVIDIA GPU with CUDA 12.8, its driver, NVIDIA Docker runtime, `uv`, Git, C++20 and OpenBLAS headers.

## Build and test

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

## Profile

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

Save Nsight screenshots and inspect transfer time, DRAM traffic, occupancy and bank conflicts.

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

## Compare servers

Run one server at a time. Match token IDs and greedy sampling. Record KV policy and precision (FP32 here, BF16 elsewhere).

Native server.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=build-gpu:python .venv/bin/python -m server \
  --backend cuda --max-batch 32 --token-budget 128 --prefill-chunk 32 --port 8000
```

llama.cpp.

```bash
./scripts/prepare-llama.sh cuda
CUDA_VISIBLE_DEVICES=0 build-llama-cuda-b12977/bin/llama-server \
  --model models/qwen2.5-0.5b-b12977-bf16.gguf --port 8000 --n-gpu-layers 99 \
  --host 127.0.0.1 --ctx-size 8192 --parallel 32 \
  --cache-ram 0 --no-cache-prompt --cache-type-k bf16 --cache-type-v bf16
```

vLLM.

```bash
docker run --rm --gpus device=0 -p 127.0.0.1:8000:8000 \
  -v "$PWD/models:/models:ro" -e HF_HUB_OFFLINE=1 --ipc=host \
  vllm/vllm-openai:v0.10.2 --model /models/qwen2.5-0.5b \
  --served-model-name qwen2.5-0.5b --dtype bfloat16 --max-model-len 256 \
  --max-num-seqs 32 --max-num-batched-tokens 128 --enable-chunked-prefill \
  --no-enable-prefix-caching
```

Set `engine` and record idle memory before startup.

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

Also record llama.cpp's `/completion` timings and vLLM's `/metrics` prefill and decode histograms before and after each cohort.
