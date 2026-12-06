#include "ie/ops.hpp"

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ie {
Format parse_format(const std::string &name) {
  if (name == "fp32")
    return Format::fp32;
  if (name == "int8")
    return Format::int8;
  if (name == "int4")
    return Format::int4;
  throw std::invalid_argument("format must be fp32, int8 or int4");
}

Matrix::Matrix(int rows, int cols, Floats values, Format format, int group)
    : rows_(rows), cols_(cols), group_(group), format_(format) {
  if (rows <= 0 || cols <= 0 || group <= 0 ||
      values.size() != static_cast<std::size_t>(rows) * cols) {
    throw std::invalid_argument("invalid weight dimensions or group size");
  }
  if (format == Format::fp32) {
    dense_ = std::move(values);
    return;
  }
  const int limit = format == Format::int8 ? 127 : 7;
  const int groups = 1 + (cols - 1) / group;
  const std::size_t stride = format == Format::int8 ? cols : 1 + (cols - 1) / 2;
  packed_.resize(rows * stride);
  scales_.resize(static_cast<std::size_t>(rows) * groups);
  for (int r = 0; r < rows; ++r) {
    const auto source =
        View(values).subspan(static_cast<std::size_t>(r) * cols, cols);
    for (int g = 0; g < groups; ++g) {
      const int start = g * group;
      const int end = start + std::min(group, cols - start);
      float peak = 0;
      for (int i = start; i < end; ++i) {
        if (!std::isfinite(source[i]))
          throw std::invalid_argument("non-finite quantized weight");
        peak = std::max(peak, std::abs(source[i]));
      }
      const float scale =
          peak == 0 ? 1
                    : std::max(peak / limit,
                               std::numeric_limits<float>::denorm_min());
      scales_[static_cast<std::size_t>(r) * groups + g] = scale;
      for (int i = start; i < end; ++i) {
        const int q = std::clamp(
            static_cast<int>(std::round(source[i] / scale)), -limit, limit);
        if (format == Format::int8) {
          packed_[r * stride + i] = static_cast<std::uint8_t>(q + 128);
        } else {
          packed_[r * stride + i / 2] |= (q + 8) << (4 * (i % 2));
        }
      }
    }
  }
}

void Matrix::row(int index, std::span<float> out) const {
  if (index < 0 || index >= rows_ ||
      out.size() != static_cast<std::size_t>(cols_)) {
    throw std::invalid_argument("invalid matrix row");
  }
  const auto r = static_cast<std::size_t>(index);
  if (format_ == Format::fp32) {
    std::copy_n(dense_.data() + r * cols_, cols_, out.data());
    return;
  }
  const int groups = 1 + (cols_ - 1) / group_;
  const std::size_t stride =
      format_ == Format::int8 ? cols_ : 1 + (cols_ - 1) / 2;
  const auto *data = packed_.data() + r * stride;
  for (int g = 0; g < groups; ++g) {
    const float scale = scales_[r * groups + g];
    const int start = g * group_;
    const int end = start + std::min(group_, cols_ - start);
    if (format_ == Format::int8) {
      for (int i = start; i < end; ++i)
        out[i] = (data[i] - 128) * scale;
    } else {
      for (int i = start; i < end; ++i)
        out[i] = (((data[i / 2] >> (4 * (i % 2))) & 15) - 8) * scale;
    }
  }
}

Floats Matrix::multiply(View input, int count, View bias) const {
  if (count <= 0 || input.size() != static_cast<std::size_t>(count) * cols_ ||
      (!bias.empty() && bias.size() != static_cast<std::size_t>(rows_))) {
    throw std::invalid_argument("invalid linear input");
  }
  Floats out(static_cast<std::size_t>(count) * rows_);
  constexpr int tile = 64;
  Floats scratch(
      format_ == Format::fp32 ? 0 : static_cast<std::size_t>(tile) * cols_);
  const int step = format_ == Format::fp32 ? rows_ : tile;
  for (int start = 0; start < rows_; start += step) {
    const int width = std::min(step, rows_ - start);
    const float *weights = dense_.data();
    if (format_ != Format::fp32) {
      for (int i = 0; i < width; ++i) {
        row(start + i, std::span(scratch).subspan(
                           static_cast<std::size_t>(i) * cols_, cols_));
      }
      weights = scratch.data();
    }
    if (count == 1) {
      cblas_sgemv(CblasRowMajor, CblasNoTrans, width, cols_, 1, weights, cols_,
                  input.data(), 1, 0, out.data() + start, 1);
    } else {
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, width, cols_,
                  1, input.data(), cols_, weights, cols_, 0, out.data() + start,
                  rows_);
    }
  }
  if (!bias.empty()) {
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] += bias[i % rows_];
  }
  return out;
}

std::size_t Matrix::bytes() const {
  return packed_.size() + sizeof(float) * (dense_.size() + scales_.size());
}

Floats Ops::linear(const Matrix &w, View input, int count, View bias) {
  return w.multiply(input, count, bias);
}

Floats Ops::norm(View x, View w, float epsilon) {
  if (w.empty() || x.size() % w.size() || epsilon <= 0) {
    throw std::invalid_argument("invalid RMSNorm input");
  }
  Floats out(x.size());
  for (std::size_t start = 0; start < x.size(); start += w.size()) {
    const auto row = x.subspan(start, w.size());
    const float squares =
        std::inner_product(row.begin(), row.end(), row.begin(), 0.0f);
    const float inv = 1 / std::sqrt(squares / w.size() + epsilon);
    for (std::size_t i = 0; i < w.size(); ++i)
      out[start + i] = row[i] * inv * w[i];
  }
  return out;
}

void Ops::rope(std::span<float> row, int dim, int position, float theta) {
  if (dim <= 0 || dim % 2 || row.size() % dim || position < 0 || theta <= 0) {
    throw std::invalid_argument("invalid RoPE input");
  }
  const int half = dim / 2;
  for (int i = 0; i < half; ++i) {
    const double angle = position * std::pow(static_cast<double>(theta),
                                             -static_cast<double>(i) / half);
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    for (std::size_t h = 0; h < row.size(); h += dim) {
      const float a = row[h + i];
      const float b = row[h + half + i];
      row[h + i] = a * cosine - b * sine;
      row[h + half + i] = b * cosine + a * sine;
    }
  }
}

Floats Ops::softmax(View x) {
  if (x.empty())
    throw std::invalid_argument("empty softmax");
  const float peak = *std::max_element(x.begin(), x.end());
  Floats out(x.size());
  float total = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    out[i] = std::exp(x[i] - peak);
    total += out[i];
  }
  for (auto &value : out)
    value /= total;
  return out;
}

Floats Ops::attention(View q, View keys, View values, int kv_heads, int dim,
                      bool tiled) {
  if (kv_heads <= 0 || dim <= 0 || q.empty() || keys.empty() ||
      keys.size() != values.size()) {
    throw std::invalid_argument("invalid attention input");
  }
  const auto width = static_cast<std::size_t>(kv_heads) * dim;
  if (q.size() % width || keys.size() % width)
    throw std::invalid_argument("invalid attention shape");
  const auto tokens = keys.size() / width;
  const auto queries_per_kv = q.size() / width;
  const float scale = 1 / std::sqrt(static_cast<float>(dim));
  Floats out(q.size());
  Floats scores(tiled ? 0 : tokens);
  for (std::size_t head = 0; head < q.size() / dim; ++head) {
    const float *query = q.data() + head * dim;
    float *result = out.data() + head * dim;
    const auto offset = (head / queries_per_kv) * dim;
    float peak = -std::numeric_limits<float>::infinity();
    float denominator = 0;
    for (std::size_t t = 0; t < tokens; ++t) {
      const auto index = t * width + offset;
      const float score =
          cblas_sdot(dim, query, 1, keys.data() + index, 1) * scale;
      if (tiled) {
        const float new_peak = std::max(peak, score);
        const float history = std::exp(peak - new_peak);
        const float weight = std::exp(score - new_peak);
        denominator = denominator * history + weight;
        peak = new_peak;
        for (int d = 0; d < dim; ++d)
          result[d] = result[d] * history + weight * values[index + d];
      } else {
        scores[t] = score;
      }
    }
    if (tiled) {
      for (int d = 0; d < dim; ++d)
        result[d] /= denominator;
    } else {
      const auto probabilities = softmax(scores);
      for (std::size_t t = 0; t < tokens; ++t) {
        const auto index = t * width + offset;
        for (int d = 0; d < dim; ++d)
          result[d] += probabilities[t] * values[index + d];
      }
    }
  }
  return out;
}

#ifdef IE_CUDA
std::unique_ptr<Ops> make_cuda_ops();
#endif

std::unique_ptr<Ops> make_ops(const std::string &backend) {
  if (backend == "cpu")
    return std::make_unique<Ops>();
#ifdef IE_CUDA
  if (backend == "cuda")
    return make_cuda_ops();
#else
  if (backend == "cuda")
    throw std::runtime_error("CUDA backend was disabled at build time");
#endif
  throw std::invalid_argument("backend must be cpu or cuda");
}
} // namespace ie
