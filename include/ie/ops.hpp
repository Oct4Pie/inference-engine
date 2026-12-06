#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ie {
using Floats = std::vector<float>;
using View = std::span<const float>;

enum class Format { fp32, int8, int4 };
Format parse_format(const std::string &name);

class Matrix {
public:
  Matrix(int rows, int cols, Floats values, Format format = Format::fp32,
         int group = 64);
  void row(int index, std::span<float> out) const;
  Floats multiply(View input, int count, View bias = {}) const;
  std::size_t bytes() const;
  int rows() const { return rows_; }
  int cols() const { return cols_; }
  View dense() const { return dense_; }
  const std::vector<std::uint8_t> &packed() const { return packed_; }
  View scales() const { return scales_; }
  int group() const { return group_; }
  Format format() const { return format_; }

private:
  int rows_, cols_, group_;
  Format format_;
  Floats dense_, scales_;
  std::vector<std::uint8_t> packed_;
};

class Ops {
public:
  virtual ~Ops() = default;
  virtual void register_weight(const Matrix &) {}
  virtual Floats linear(const Matrix &w, View input, int count, View bias = {});
  virtual Floats norm(View x, View w, float epsilon);
  virtual void rope(std::span<float> row, int dim, int position, float theta);
  virtual Floats softmax(View x);
  // keys and values are [tokens, kv_heads, dimension], query is [query_heads,
  // dimension].
  virtual Floats attention(View q, View keys, View values, int kv_heads,
                           int dim, bool tiled);
};

std::unique_ptr<Ops> make_ops(const std::string &backend);
} // namespace ie
