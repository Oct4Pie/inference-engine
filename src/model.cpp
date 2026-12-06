#include "ie/model.hpp"

#include "ie/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace ie {
namespace {
int config_integer(const nlohmann::json &config, const char *key) {
  const auto &value = config.at(key);
  if (!value.is_number_integer() || value < 0 ||
      value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(std::string("invalid integer model config: ") +
                                key);
  }
  return value.get<int>();
}
} // namespace

struct Projection {
  Matrix matrix;
  Floats bias;

  Projection(const SafeTensors &file, const std::string &prefix, int out,
             int in, Format format, int group, bool biased = false)
      : matrix(out, in, file.read(prefix + ".weight", {out, in}), format,
               group),
        bias(biased ? file.read(prefix + ".bias", {out}) : Floats{}) {}

  Floats apply(Ops &ops, View x, int rows) const {
    return ops.linear(matrix, x, rows, bias);
  }
  std::size_t bytes() const {
    return matrix.bytes() + sizeof(float) * bias.size();
  }
};

class Layer {
public:
  Layer(const SafeTensors &file, const std::string &prefix, int hidden, int kv,
        int mlp, Format format, int group)
      : norm1(file.read(prefix + ".input_layernorm.weight", {hidden})),
        norm2(file.read(prefix + ".post_attention_layernorm.weight", {hidden})),
        q(file, prefix + ".self_attn.q_proj", hidden, hidden, format, group,
          true),
        k(file, prefix + ".self_attn.k_proj", kv, hidden, format, group, true),
        v(file, prefix + ".self_attn.v_proj", kv, hidden, format, group, true),
        o(file, prefix + ".self_attn.o_proj", hidden, hidden, format, group),
        gate(file, prefix + ".mlp.gate_proj", mlp, hidden, format, group),
        up(file, prefix + ".mlp.up_proj", mlp, hidden, format, group),
        down(file, prefix + ".mlp.down_proj", hidden, mlp, format, group) {}

  std::size_t bytes() const {
    return sizeof(float) * (norm1.size() + norm2.size()) + q.bytes() +
           k.bytes() + v.bytes() + o.bytes() + gate.bytes() + up.bytes() +
           down.bytes();
  }

  Floats norm1, norm2;
  Projection q, k, v, o, gate, up, down;
};

Sequence::Sequence(std::shared_ptr<const int> owner, int page_size, int layers,
                   int width)
    : owner_(std::move(owner)), page_size_(page_size), layers_(layers),
      width_(width) {}

std::size_t Sequence::pages() const {
  const int committed = length();
  return committed ? 1 + (committed - 1) / page_size_ : 0;
}

std::size_t Sequence::bytes() const {
  return pages() * page_size_ * layers_ * width_ * 2 * sizeof(float);
}

void Sequence::prepare(int length) {
  const auto required = static_cast<std::size_t>(1 + (length - 1) / page_size_);
  while (pages_.size() < required) {
    pages_.emplace_back(static_cast<std::size_t>(page_size_) * layers_ *
                        width_ * 2);
  }
}

void Sequence::set(int layer, int position, View key, View value) {
  auto &page = pages_[position / page_size_];
  const auto offset =
      (static_cast<std::size_t>(layer) * page_size_ + position % page_size_) *
      width_ * 2;
  std::copy(key.begin(), key.end(), page.data() + offset);
  std::copy(value.begin(), value.end(), page.data() + offset + width_);
}

void Sequence::gather(int layer, int length, Floats &keys,
                      Floats &values) const {
  keys.resize(static_cast<std::size_t>(length) * width_);
  values.resize(keys.size());
  for (int position = 0; position < length; ++position) {
    const auto &page = pages_[position / page_size_];
    const auto offset =
        (static_cast<std::size_t>(layer) * page_size_ + position % page_size_) *
        width_ * 2;
    const auto dest = static_cast<std::size_t>(position) * width_;
    std::copy_n(page.data() + offset, width_, keys.data() + dest);
    std::copy_n(page.data() + offset + width_, width_, values.data() + dest);
  }
}

Model::Model(const std::filesystem::path &directory, const std::string &backend,
             Format format, int group, int page_size, bool tiled)
    : page_size_(page_size), tiled_(tiled), ops_(make_ops(backend)) {
  std::ifstream config_file(directory / "config.json");
  if (!config_file)
    throw std::runtime_error("cannot open model config");
  const auto config = nlohmann::json::parse(config_file);
  if (config.at("model_type") != "qwen2" ||
      !config.at("tie_word_embeddings").get<bool>() ||
      config.at("hidden_act") != "silu" ||
      config.value("use_sliding_window", false) ||
      (config.contains("rope_scaling") &&
       !config.at("rope_scaling").is_null())) {
    throw std::invalid_argument(
        "checkpoint must use supported Qwen2 configuration");
  }
  hidden_ = config_integer(config, "hidden_size");
  const int heads = config_integer(config, "num_attention_heads");
  kv_heads_ = config_integer(config, "num_key_value_heads");
  vocab_ = config_integer(config, "vocab_size");
  eos_ = config_integer(config, "eos_token_id");
  context_ = config_integer(config, "max_position_embeddings");
  epsilon_ = config.at("rms_norm_eps");
  theta_ = config.at("rope_theta");
  const int depth = config_integer(config, "num_hidden_layers");
  const int mlp = config_integer(config, "intermediate_size");
  if (hidden_ <= 0 || heads <= 0 || kv_heads_ <= 0 || heads % kv_heads_ ||
      hidden_ % heads || vocab_ <= 0 || eos_ >= vocab_ || context_ <= 0 ||
      depth <= 0 || mlp <= 0 || page_size_ <= 0 || page_size_ > context_ ||
      group <= 0 || !std::isfinite(epsilon_) || epsilon_ <= 0 ||
      !std::isfinite(theta_) || theta_ <= 0) {
    throw std::invalid_argument("invalid model dimensions");
  }
  dim_ = hidden_ / heads;
  if (dim_ % 2)
    throw std::invalid_argument("RoPE requires even head dimension");
  const SafeTensors file(directory / "model.safetensors");
  embeddings_ = std::make_unique<Matrix>(
      vocab_, hidden_,
      file.read("model.embed_tokens.weight", {vocab_, hidden_}), format, group);
  final_norm_ = file.read("model.norm.weight", {hidden_});
  layers_.reserve(depth);
  for (int i = 0; i < depth; ++i) {
    layers_.emplace_back(file, "model.layers." + std::to_string(i), hidden_,
                         kv_heads_ * dim_, mlp, format, group);
  }
  ops_->register_weight(*embeddings_);
  for (const auto &layer : layers_) {
    for (const auto *projection : {&layer.q, &layer.k, &layer.v, &layer.o,
                                   &layer.gate, &layer.up, &layer.down}) {
      ops_->register_weight(projection->matrix);
    }
  }
}

Model::~Model() = default;

std::shared_ptr<Sequence> Model::sequence() const {
  return std::shared_ptr<Sequence>(
      new Sequence(identity_, page_size_, layers_.size(), kv_heads_ * dim_));
}

std::size_t Model::weight_bytes() const {
  std::size_t bytes = embeddings_->bytes() + sizeof(float) * final_norm_.size();
  for (const auto &layer : layers_)
    bytes += layer.bytes();
  return bytes;
}

std::vector<Logits> Model::step(const std::vector<Input> &batch) {
  const std::lock_guard lock(mutex_);
  std::unordered_set<const Sequence *> seen;
  std::vector<int> starts, positions;
  int rows = 0;
  for (const auto &job : batch) {
    if (!job.sequence || job.sequence->owner_ != identity_ ||
        !seen.insert(job.sequence.get()).second || job.tokens.empty() ||
        job.tokens.size() >
            static_cast<std::size_t>(context_ - job.sequence->length()) ||
        job.tokens.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max() - rows) ||
        std::any_of(job.tokens.begin(), job.tokens.end(),
                    [this](int t) { return t < 0 || t >= vocab_; })) {
      throw std::invalid_argument(
          "invalid sequence, tokens or context in batch");
    }
    starts.push_back(rows);
    positions.push_back(job.sequence->length());
    rows += static_cast<int>(job.tokens.size());
  }
  if (batch.empty())
    return {};
  starts.push_back(rows);
  const int kv_width = kv_heads_ * dim_;
  try {
    Floats x(static_cast<std::size_t>(rows) * hidden_);
    for (std::size_t j = 0; j < batch.size(); ++j) {
      const auto &job = batch[j];
      job.sequence->prepare(positions[j] + job.tokens.size());
      for (std::size_t t = 0; t < job.tokens.size(); ++t) {
        embeddings_->row(
            job.tokens[t],
            std::span(x).subspan((starts[j] + t) * hidden_, hidden_));
      }
    }
    Floats keys, values;
    for (std::size_t layer_id = 0; layer_id < layers_.size(); ++layer_id) {
      const auto &layer = layers_[layer_id];
      const auto normalized = ops_->norm(x, layer.norm1, epsilon_);
      auto q = layer.q.apply(*ops_, normalized, rows);
      auto k = layer.k.apply(*ops_, normalized, rows);
      auto v = layer.v.apply(*ops_, normalized, rows);
      Floats attended(x.size());
      for (std::size_t j = 0; j < batch.size(); ++j) {
        auto &state = *batch[j].sequence;
        for (int row = starts[j]; row < starts[j + 1]; ++row) {
          const int position = positions[j] + (row - starts[j]);
          auto query = std::span(q).subspan(
              static_cast<std::size_t>(row) * hidden_, hidden_);
          auto key = std::span(k).subspan(
              static_cast<std::size_t>(row) * kv_width, kv_width);
          ops_->rope(query, dim_, position, theta_);
          ops_->rope(key, dim_, position, theta_);
          state.set(layer_id, position, key,
                    View(v).subspan(static_cast<std::size_t>(row) * kv_width,
                                    kv_width));
        }
        state.gather(layer_id, positions[j] + (starts[j + 1] - starts[j]), keys,
                     values);
        for (int row = starts[j]; row < starts[j + 1]; ++row) {
          const auto offset = static_cast<std::size_t>(row) * hidden_;
          const auto entries =
              static_cast<std::size_t>(positions[j] + (row - starts[j]) + 1) *
              kv_width;
          const auto result = ops_->attention(
              View(q).subspan(offset, hidden_), View(keys).first(entries),
              View(values).first(entries), kv_heads_, dim_, tiled_);
          std::copy(result.begin(), result.end(), attended.data() + offset);
        }
      }
      const auto output = layer.o.apply(*ops_, attended, rows);
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += output[i];
      const auto post = ops_->norm(x, layer.norm2, epsilon_);
      auto gate = layer.gate.apply(*ops_, post, rows);
      const auto up = layer.up.apply(*ops_, post, rows);
      for (std::size_t i = 0; i < gate.size(); ++i)
        gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
      const auto down = layer.down.apply(*ops_, gate, rows);
      for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += down[i];
    }
    std::vector<Logits> results(batch.size());
    Floats selected;
    int output_rows = 0;
    for (std::size_t j = 0; j < batch.size(); ++j) {
      if (!batch[j].logits)
        continue;
      const int first = batch[j].all_logits ? starts[j] : starts[j + 1] - 1;
      const int count = starts[j + 1] - first;
      results[j].rows = count;
      output_rows += count;
      selected.insert(
          selected.end(), x.data() + static_cast<std::size_t>(first) * hidden_,
          x.data() + static_cast<std::size_t>(starts[j + 1]) * hidden_);
    }
    if (output_rows) {
      const auto logits = ops_->linear(
          *embeddings_, ops_->norm(selected, final_norm_, epsilon_),
          output_rows);
      std::size_t offset = 0;
      for (auto &result : results) {
        const auto size = static_cast<std::size_t>(result.rows) * vocab_;
        result.data.assign(logits.data() + offset,
                           logits.data() + offset + size);
        offset += size;
      }
    }
    for (std::size_t j = 0; j < batch.size(); ++j) {
      batch[j].sequence->length_ = positions[j] + batch[j].tokens.size();
    }
    return results;
  } catch (...) {
    // Lengths are still committed. A retry overwrites tentative slots in the
    // last page.
    for (const auto &job : batch) {
      auto &sequence = *job.sequence;
      sequence.pages_.resize(sequence.pages());
    }
    throw;
  }
}
} // namespace ie
