#include "ie/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace ie {
SafeTensors::SafeTensors(const std::filesystem::path &file) {
  static_assert(std::endian::native == std::endian::little);
  const int descriptor = open(file.c_str(), O_RDONLY);
  if (descriptor < 0)
    throw std::runtime_error("cannot open " + file.string());
  struct stat info{};
  if (fstat(descriptor, &info) != 0 || info.st_size < 8) {
    close(descriptor);
    throw std::runtime_error("invalid SafeTensors file size");
  }
  size_ = info.st_size;
  const auto *mapped = static_cast<const std::byte *>(
      mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, descriptor, 0));
  close(descriptor);
  if (mapped == MAP_FAILED)
    throw std::runtime_error("cannot map SafeTensors file");
  mapping_ = mapped;
  try {
    std::uint64_t length;
    std::memcpy(&length, mapping_, sizeof(length));
    if (length > size_ - 8 || length > 100'000'000) {
      throw std::runtime_error("invalid SafeTensors header size");
    }
    data_offset_ = 8 + length;
    const auto *begin = reinterpret_cast<const char *>(mapping_ + 8);
    header_ = nlohmann::json::parse(begin, begin + length);
    if (!header_.is_object())
      throw std::runtime_error("invalid SafeTensors header");
  } catch (...) {
    munmap(const_cast<std::byte *>(mapping_), size_);
    throw;
  }
}

SafeTensors::~SafeTensors() {
  munmap(const_cast<std::byte *>(mapping_), size_);
}

Floats SafeTensors::read(const std::string &name,
                         std::initializer_list<int> expected) const {
  const auto &entry = header_.at(name);
  const auto &shape = entry.at("shape");
  if (shape != nlohmann::json(expected) ||
      !std::all_of(shape.begin(), shape.end(), [](const auto &extent) {
        return extent.is_number_integer();
      })) {
    throw std::runtime_error("unexpected shape: " + name);
  }
  const auto &offsets = entry.at("data_offsets");
  if (!offsets.is_array() || offsets.size() != 2 ||
      !offsets[0].is_number_integer() || !offsets[1].is_number_integer()) {
    throw std::runtime_error("invalid tensor offsets: " + name);
  }
  const auto start = offsets[0].get<std::uint64_t>();
  const auto end = offsets[1].get<std::uint64_t>();
  const auto dtype = entry.at("dtype").get<std::string>();
  if (dtype != "F32" && dtype != "BF16")
    throw std::runtime_error("unsupported dtype: " + dtype);
  const std::size_t stride = dtype == "F32" ? 4 : 2;
  // Negative offsets convert to values larger than any mapped file.
  if (start > end || end > size_ - data_offset_) {
    throw std::runtime_error("invalid tensor offsets: " + name);
  }
  const auto bytes = static_cast<std::size_t>(end - start);
  std::size_t count = 1;
  for (int extent : expected) {
    if (extent <= 0 || count > bytes / stride / extent) {
      throw std::runtime_error("invalid tensor extent: " + name);
    }
    count *= extent;
  }
  if (count * stride != bytes)
    throw std::runtime_error("invalid tensor length: " + name);
  const auto *source = mapping_ + data_offset_ + start;
  Floats out(count);
  if (dtype == "F32") {
    std::memcpy(out.data(), source, bytes);
  } else {
    for (std::size_t i = 0; i < count; ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, source + 2 * i, 2);
      out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
  }
  return out;
}
} // namespace ie
