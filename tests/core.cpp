#include "ie/ops.hpp"
#include "ie/safetensors.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

using ie::Floats;

TEST(Matrix, RaggedGroupsAndOddNibbleStride) {
  const Floats data{0, 0, 0, -6, 6, 1, -7, 7, 2, -1.1f};
  const ie::Matrix matrix(2, 5, data, ie::Format::int4, 3);
  Floats decoded(5);
  matrix.row(0, decoded);
  EXPECT_EQ(decoded, (Floats{0, 0, 0, -6, 6}));
  matrix.row(1, decoded);
  EXPECT_EQ(decoded, (Floats{1, -7, 7, 2, -8.0f / 7}));
  EXPECT_EQ(matrix.bytes(), 6 + 4 * sizeof(float));
  const auto result =
      matrix.multiply(Floats{0, 1, 0, 0, 0, 0, 0, 0, 1, 0}, 2, Floats{1, 2});
  EXPECT_EQ(result, (Floats{1, -5, -5, 4}));
  EXPECT_THROW(matrix.row(2, decoded), std::invalid_argument);
  EXPECT_THROW(matrix.multiply(Floats{1}, 1), std::invalid_argument);
}

TEST(Matrix, TinyAndNonFiniteWeights) {
  const auto tiny = std::numeric_limits<float>::denorm_min();
  for (const auto format : {ie::Format::int8, ie::Format::int4}) {
    const ie::Matrix matrix(1, 2, Floats{tiny, -tiny}, format, 2);
    Floats decoded(2);
    matrix.row(0, decoded);
    EXPECT_EQ(decoded, (Floats{tiny, -tiny}));
    EXPECT_THROW(ie::Matrix(1, 1,
                            Floats{std::numeric_limits<float>::infinity()},
                            format, 1),
                 std::invalid_argument);
    EXPECT_THROW(ie::Matrix(1, 1,
                            Floats{std::numeric_limits<float>::quiet_NaN()},
                            format, 1),
                 std::invalid_argument);
  }
}

TEST(Ops, StableSoftmaxAndCausalPrefix) {
  ie::Ops ops;
  const auto distribution = ops.softmax(Floats{10000, 10000, 9999});
  EXPECT_NEAR(distribution[0], 1 / (2 + std::exp(-1.0)), 1e-6);
  const Floats query{1, 0, -1, 0};
  const Floats keys{1, 0, -1, 0};
  const Floats values{1, 3, 2, 4};
  const auto naive = ops.attention(query, keys, values, 1, 2, false);
  const auto online = ops.attention(query, keys, values, 1, 2, true);
  for (std::size_t i = 0; i < naive.size(); ++i)
    EXPECT_NEAR(online[i], naive[i], 1e-6);
  EXPECT_LT(online[0], online[2]);
  EXPECT_THROW(ops.attention(query, keys, values, 3, 2, true),
               std::invalid_argument);
}

TEST(SafeTensors, ReadsBfloatAndRejectsInvalidRanges) {
  const auto path = std::filesystem::current_path() / "test-safetensors.bin";
  const std::string header =
      R"({"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"bad":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
  {
    std::ofstream file(path, std::ios::binary);
    const std::uint64_t size = header.size();
    const std::uint16_t values[]{0x3f80, 0xc000};
    file.write(reinterpret_cast<const char *>(&size), sizeof(size));
    file << header;
    file.write(reinterpret_cast<const char *>(values), sizeof(values));
  }
  const ie::SafeTensors file(path);
  EXPECT_EQ(file.read("x", {2}), (Floats{1, -2}));
  EXPECT_THROW(file.read("x", {1, 2}), std::runtime_error);
  EXPECT_THROW(file.read("bad", {2}), std::runtime_error);
  std::filesystem::remove(path);
}

TEST(SafeTensors, RejectsFractionalMetadata) {
  const auto path =
      std::filesystem::current_path() / "test-safetensors-fractional.bin";
  const std::string header = R"({
    "shape":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]},
    "offsets":{"dtype":"F32","shape":[1],"data_offsets":[0.5,4.5]}
  })";
  {
    std::ofstream output(path, std::ios::binary);
    const std::uint64_t size = header.size();
    const float value = 3.0f;
    output.write(reinterpret_cast<const char *>(&size), sizeof(size));
    output << header;
    output.write(reinterpret_cast<const char *>(&value), sizeof(value));
  }
  {
    const ie::SafeTensors file(path);
    EXPECT_THROW(file.read("shape", {1}), std::runtime_error);
    EXPECT_THROW(file.read("offsets", {1}), std::runtime_error);
  }
  std::filesystem::remove(path);
}
