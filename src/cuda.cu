#include "ie/ops.hpp"

#include "ie/cuda.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace ie {
namespace {
constexpr int threads = 128;
constexpr int warp = 32;
constexpr int tile = 16;

void check(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}

void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS status " + std::to_string(status));
  }
}

template <typename T> class Buffer {
public:
  Buffer() = default;
  ~Buffer() {
    if (pointer_)
      cudaFree(pointer_);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  T *reserve(std::size_t count) {
    if (count > capacity_) {
      T *next = nullptr;
      check(cudaMalloc(&next, count * sizeof(T)));
      if (pointer_)
        cudaFree(pointer_);
      pointer_ = next;
      capacity_ = count;
    }
    return pointer_;
  }

  const T *upload(std::span<const T> values) {
    auto *target = reserve(values.size());
    if (!values.empty()) {
      check(cudaMemcpy(target, values.data(), values.size_bytes(),
                       cudaMemcpyHostToDevice));
    }
    return target;
  }

private:
  T *pointer_ = nullptr;
  std::size_t capacity_ = 0;
};

Floats download(const float *data, std::size_t count) {
  Floats out(count);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), data, count * sizeof(float),
                   cudaMemcpyDeviceToHost));
  return out;
}

__device__ float warp_sum(float value) {
  for (int offset = warp / 2; offset; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__device__ float block_sum(float value, float *scratch) {
  value = warp_sum(value);
  const int lane = threadIdx.x % warp;
  if (lane == 0)
    scratch[threadIdx.x / warp] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0;
    for (int w = 0; w < threads / warp; ++w)
      total += scratch[w];
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

__global__ void rms_norm(const float *x, const float *w, float *out, int cols,
                         float epsilon) {
  __shared__ float scratch[threads / warp];
  const auto start = static_cast<std::size_t>(blockIdx.x) * cols;
  float sum = 0;
  for (int d = threadIdx.x; d < cols; d += blockDim.x)
    sum += x[start + d] * x[start + d];
  const float inv = rsqrtf(block_sum(sum, scratch) / cols + epsilon);
  for (int d = threadIdx.x; d < cols; d += blockDim.x)
    out[start + d] = x[start + d] * inv * w[d];
}

__global__ void rotate(float *x, int heads, int dim, int position,
                       float theta) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int half = dim / 2;
  if (pair >= heads * half)
    return;
  const int offset = (pair / half) * dim + pair % half;
  const double angle = position * pow(static_cast<double>(theta),
                                      -static_cast<double>(pair % half) / half);
  double sine_precise, cosine_precise;
  sincos(angle, &sine_precise, &cosine_precise);
  const float sine = sine_precise, cosine = cosine_precise;
  const float a = x[offset], b = x[offset + half];
  x[offset] = a * cosine - b * sine;
  x[offset + half] = b * cosine + a * sine;
}

__global__ void softmax_rows(const float *x, float *out, int cols) {
  __shared__ float maxima[threads];
  __shared__ float scratch[threads / warp];
  const auto start = static_cast<std::size_t>(blockIdx.x) * cols;
  float peak = -CUDART_INF_F;
  for (int i = threadIdx.x; i < cols; i += blockDim.x)
    peak = fmaxf(peak, x[start + i]);
  maxima[threadIdx.x] = peak;
  __syncthreads();
  for (int half = threads / 2; half; half /= 2) {
    if (threadIdx.x < half)
      maxima[threadIdx.x] =
          fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + half]);
    __syncthreads();
  }
  peak = maxima[0];
  float sum = 0;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float value = expf(x[start + i] - peak);
    out[start + i] = value;
    sum += value;
  }
  const float denominator = block_sum(sum, scratch);
  for (int i = threadIdx.x; i < cols; i += blockDim.x)
    out[start + i] /= denominator;
}

__global__ void add_bias(float *out, const float *bias, std::size_t size,
                         int cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size)
    out[i] += bias[i % cols];
}

__global__ void quant_linear(const std::uint8_t *packed, const float *scales,
                             const float *x, float *out, int rows, int cols,
                             int group, bool int4) {
  const int lane = threadIdx.x % warp;
  const int row = blockIdx.x * (threads / warp) + threadIdx.x / warp;
  if (row >= rows)
    return;
  const int stride = int4 ? 1 + (cols - 1) / 2 : cols;
  const int groups = 1 + (cols - 1) / group;
  const auto *weights = packed + static_cast<std::size_t>(row) * stride;
  const auto *row_scales = scales + static_cast<std::size_t>(row) * groups;
  const auto *input = x + static_cast<std::size_t>(blockIdx.y) * cols;
  float dot = 0;
  for (int i = lane; i < cols; i += warp) {
    const int q = int4 ? (((weights[i / 2] >> (4 * (i % 2))) & 15) - 8)
                       : weights[i] - 128;
    dot += input[i] * (q * row_scales[i / group]);
  }
  dot = warp_sum(dot);
  if (lane == 0)
    out[static_cast<std::size_t>(blockIdx.y) * rows + row] = dot;
}

__global__ void attention_scores(const float *q, const float *k, float *scores,
                                 int tokens, int dim, int kv_heads, int ratio) {
  const int head = blockIdx.y;
  const int token = blockIdx.x;
  const auto offset =
      (static_cast<std::size_t>(token) * kv_heads + head / ratio) * dim;
  float dot = 0;
  for (int d = threadIdx.x; d < dim; d += warp)
    dot += q[head * dim + d] * k[offset + d];
  dot = warp_sum(dot);
  if (threadIdx.x == 0)
    scores[static_cast<std::size_t>(head) * tokens + token] = dot * rsqrtf(dim);
}

__global__ void attention_values(const float *probs, const float *v, float *out,
                                 int tokens, int dim, int kv_heads, int ratio) {
  const int head = blockIdx.x;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float result = 0;
    for (int t = 0; t < tokens; ++t) {
      const auto index =
          (static_cast<std::size_t>(t) * kv_heads + head / ratio) * dim + d;
      result += probs[static_cast<std::size_t>(head) * tokens + t] * v[index];
    }
    out[head * dim + d] = result;
  }
}

__global__ void attention_tiled(const float *q, const float *k, const float *v,
                                float *out, int tokens, int dim, int kv_heads,
                                int ratio) {
  extern __shared__ float staging[];
  float *keys = staging;
  float *values = staging + tile * dim;
  __shared__ float scores[tile], carry, denominator, peak;
  const int head = blockIdx.x;
  const int lane = threadIdx.x % warp;
  const int warp_id = threadIdx.x / warp;
  const int d = threadIdx.x;
  float result = 0;
  if (d == 0) {
    peak = -CUDART_INF_F;
    denominator = 0;
  }
  for (int start = 0; start < tokens; start += tile) {
    const int count = min(tile, tokens - start);
    for (int i = d; i < count * dim; i += blockDim.x) {
      const auto offset =
          (static_cast<std::size_t>(start + i / dim) * kv_heads +
           head / ratio) *
              dim +
          i % dim;
      keys[i] = k[offset];
      values[i] = v[offset];
    }
    __syncthreads();
    for (int t = warp_id; t < count; t += threads / warp) {
      float dot = 0;
      for (int col = lane; col < dim; col += warp)
        dot += q[head * dim + col] * keys[t * dim + col];
      dot = warp_sum(dot);
      if (lane == 0)
        scores[t] = dot * rsqrtf(dim);
    }
    __syncthreads();
    if (d == 0) {
      float next = peak;
      for (int t = 0; t < count; ++t)
        next = fmaxf(next, scores[t]);
      carry = expf(peak - next);
      denominator *= carry;
      for (int t = 0; t < count; ++t) {
        scores[t] = expf(scores[t] - next);
        denominator += scores[t];
      }
      peak = next;
    }
    __syncthreads();
    if (d < dim) {
      result *= carry;
      for (int t = 0; t < count; ++t)
        result += scores[t] * values[t * dim + d];
    }
    __syncthreads(); // Readers must finish before the next tile reuses shared
                     // memory.
  }
  if (d < dim)
    out[head * dim + d] = result / denominator;
}

struct DeviceWeight {
  Buffer<float> floats;
  Buffer<std::uint8_t> integers;
  const float *data = nullptr;
  const std::uint8_t *packed = nullptr;

  explicit DeviceWeight(const Matrix &w) {
    if (w.format() == Format::fp32) {
      data = floats.upload(w.dense());
    } else {
      data = floats.upload(w.scales());
      packed = integers.upload(w.packed());
    }
  }
};

class CudaOps : public Ops {
public:
  CudaOps() { check(cublasCreate(&handle_)); }
  ~CudaOps() override { cublasDestroy(handle_); }

  void register_weight(const Matrix &weight) override {
    weights_.try_emplace(&weight, nullptr);
  }

  Floats linear(const Matrix &w, View input, int count, View bias) override {
    if (count <= 0 ||
        input.size() != static_cast<std::size_t>(count) * w.cols() ||
        (!bias.empty() && bias.size() != static_cast<std::size_t>(w.rows()))) {
      throw std::invalid_argument("invalid linear input");
    }
    std::unique_ptr<DeviceWeight> temporary;
    const DeviceWeight *weight;
    if (const auto found = weights_.find(&w); found != weights_.end()) {
      if (!found->second)
        found->second = std::make_unique<DeviceWeight>(w);
      weight = found->second.get();
    } else {
      temporary = std::make_unique<DeviceWeight>(w);
      weight = temporary.get();
    }
    const auto size = static_cast<std::size_t>(count) * w.rows();
    auto *out = output_.reserve(size);
    const auto *x = a_.upload(input);
    if (w.format() == Format::fp32) {
      const float alpha = 1, beta = 0;
      check(cublasSgemm(handle_, CUBLAS_OP_T, CUBLAS_OP_N, w.rows(), count,
                        w.cols(), &alpha, weight->data, w.cols(), x, w.cols(),
                        &beta, out, w.rows()));
    } else {
      if (count > 65535)
        throw std::invalid_argument("CUDA quantized batch exceeds grid limit");
      const unsigned blocks =
          (w.rows() + (threads / warp) - 1) / (threads / warp);
      quant_linear<<<dim3(blocks, count), threads>>>(
          weight->packed, weight->data, x, out, w.rows(), w.cols(), w.group(),
          w.format() == Format::int4);
    }
    if (!bias.empty()) {
      const auto *d_bias = b_.upload(bias);
      add_bias<<<(size + threads - 1) / threads, threads>>>(out, d_bias, size,
                                                            w.rows());
    }
    return download(out, size);
  }

  Floats norm(View x, View w, float epsilon) override {
    if (w.empty() || x.size() % w.size() || epsilon <= 0) {
      throw std::invalid_argument("invalid RMSNorm input");
    }
    if (x.empty())
      return {};
    auto *out = output_.reserve(x.size());
    launch_rms_norm(a_.upload(x), b_.upload(w), out, x.size() / w.size(),
                    w.size(), epsilon, nullptr);
    return download(out, x.size());
  }

  void rope(std::span<float> row, int dim, int position, float theta) override {
    if (dim <= 0 || dim % 2 || row.size() % dim || position < 0 || theta <= 0) {
      throw std::invalid_argument("invalid RoPE input");
    }
    if (row.empty())
      return;
    a_.upload(row);
    auto *input = a_.reserve(row.size());
    rotate<<<(row.size() / 2 + threads - 1) / threads, threads>>>(
        input, row.size() / dim, dim, position, theta);
    check(cudaGetLastError());
    check(cudaMemcpy(row.data(), input, row.size_bytes(),
                     cudaMemcpyDeviceToHost));
  }

  Floats softmax(View x) override {
    if (x.empty())
      throw std::invalid_argument("empty softmax");
    auto *out = output_.reserve(x.size());
    softmax_rows<<<1, threads>>>(a_.upload(x), out, x.size());
    return download(out, x.size());
  }

  Floats attention(View q, View keys, View values, int kv_heads, int dim,
                   bool tiled) override {
    if (dim <= 0 || kv_heads <= 0 || q.empty() || keys.empty() ||
        values.size() != keys.size()) {
      throw std::invalid_argument("invalid attention input");
    }
    const auto width = static_cast<std::size_t>(dim) * kv_heads;
    if (q.size() % width || keys.size() % width || q.size() / dim > 65535 ||
        keys.size() / width > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("invalid attention shape");
    }
    const int heads = q.size() / dim;
    const int tokens = keys.size() / width;
    const auto *query = a_.upload(q);
    const auto *k = b_.upload(keys);
    const auto *v = c_.upload(values);
    auto *out = output_.reserve(q.size());
    if (tiled && dim <= threads) {
      attention_tiled<<<heads, threads, 2 * tile * dim * sizeof(float)>>>(
          query, k, v, out, tokens, dim, kv_heads, heads / kv_heads);
    } else {
      auto *scores = scores_.reserve(static_cast<std::size_t>(heads) * tokens);
      attention_scores<<<dim3(tokens, heads), warp>>>(
          query, k, scores, tokens, dim, kv_heads, heads / kv_heads);
      check(cudaGetLastError());
      softmax_rows<<<heads, threads>>>(scores, scores, tokens);
      check(cudaGetLastError());
      attention_values<<<heads, threads>>>(scores, v, out, tokens, dim,
                                           kv_heads, heads / kv_heads);
    }
    return download(out, q.size());
  }

private:
  cublasHandle_t handle_{};
  std::unordered_map<const Matrix *, std::unique_ptr<DeviceWeight>> weights_;
  Buffer<float> a_, b_, c_, output_, scores_;
};
} // namespace

void launch_rms_norm(const float *x, const float *weight, float *out, int rows,
                     int cols, float epsilon, cudaStream_t stream) {
  if (!x || !weight || !out || rows <= 0 || cols <= 0 || epsilon <= 0) {
    throw std::invalid_argument("invalid device RMSNorm input");
  }
  rms_norm<<<rows, threads, 0, stream>>>(x, weight, out, cols, epsilon);
  check(cudaGetLastError());
}

std::unique_ptr<Ops> make_cuda_ops() { return std::make_unique<CudaOps>(); }
} // namespace ie
