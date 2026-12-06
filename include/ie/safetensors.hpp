#pragma once

#include "ie/ops.hpp"

#include <filesystem>
#include <initializer_list>
#include <nlohmann/json.hpp>

namespace ie {
class SafeTensors {
public:
  explicit SafeTensors(const std::filesystem::path &file);
  ~SafeTensors();
  SafeTensors(const SafeTensors &) = delete;
  SafeTensors &operator=(const SafeTensors &) = delete;
  Floats read(const std::string &name,
              std::initializer_list<int> expected) const;

private:
  const std::byte *mapping_ = nullptr;
  std::size_t size_ = 0, data_offset_ = 0;
  nlohmann::json header_;
};
} // namespace ie
