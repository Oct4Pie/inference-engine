#pragma once

#include "ie/ops.hpp"

#include <atomic>
#include <filesystem>
#include <mutex>

namespace ie {
class Layer;
class Model;

class Sequence {
 public:
  int length() const { return length_.load(); }
  std::size_t pages() const;
  std::size_t bytes() const;

 private:
  friend class Model;
  Sequence(std::shared_ptr<const int> owner, int page_size, int layers, int width);
  void prepare(int length);
  void truncate(int length);
  void set(int layer, int position, View key, View value);
  void gather(int layer, int length, Floats& keys, Floats& values) const;

  std::shared_ptr<const int> owner_;
  std::atomic<int> length_{0};
  int page_size_, layers_, width_;
  std::vector<Floats> pages_;
};

struct Input {
  std::shared_ptr<Sequence> sequence;
  std::vector<int> tokens;
  bool all_logits = false;
  bool logits = true;
};

struct Logits {
  int rows = 0;
  Floats data;
};

class Model {
 public:
  Model(const std::filesystem::path& directory, const std::string& backend,
        Format format, int group, int page_size, bool tiled);
  ~Model();
  std::shared_ptr<Sequence> sequence() const;
  std::vector<Logits> step(const std::vector<Input>& batch);
  int vocab() const { return vocab_; }
  int eos() const { return eos_; }
  int context() const { return context_; }
  std::size_t weight_bytes() const;

 private:
  int hidden_, dim_, kv_heads_, vocab_, eos_, context_, page_size_;
  float epsilon_, theta_;
  bool tiled_;
  std::shared_ptr<const int> identity_ = std::make_shared<const int>(0);
  std::unique_ptr<Matrix> embeddings_;
  Floats final_norm_;
  std::vector<Layer> layers_;
  std::unique_ptr<Ops> ops_;
  std::mutex mutex_;
};
}  // namespace ie
