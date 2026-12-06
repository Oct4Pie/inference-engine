#pragma once

#include <cuda_runtime_api.h>

namespace ie {
// Internal launch interface for device-resident benchmarks. Buffers are FP32
// and belong to the caller's current CUDA device. The caller owns
// synchronization.
void launch_rms_norm(const float *x, const float *weight, float *out, int rows,
                     int cols, float epsilon, cudaStream_t stream);
} // namespace ie
