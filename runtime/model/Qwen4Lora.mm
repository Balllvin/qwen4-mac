#include "model/Qwen4Lora.hpp"

#include "metal/abi/Lora.h"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightLayout.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace splash::model {
namespace {

enum class LoraTarget : uint8_t { Q = 0, K = 1, V = 2, O = 3 };

struct LoraSpec final {
  LoraTarget target = LoraTarget::Q;
  uint32_t inputWidth = 0;
  uint32_t outputWidth = 0;
};

struct LoraConfig final {
  uint32_t rank = 0;
  float scale = 0.0F;
};

struct LoraEntryHeader final {
  uint32_t layer = 0;
  uint8_t target = 0;
  uint8_t dtype = 0;
  uint16_t reserved = 0;
  uint32_t inputWidth = 0;
  uint32_t outputWidth = 0;
  uint32_t rank = 0;
  float scale = 0.0F;
};
static_assert(sizeof(LoraEntryHeader) == 24);

constexpr std::array<std::string_view, 8> kLayerPrefixes{
    "base_model.model.model.language_model.layers.",
    "base_model.model.language_model.model.layers.",
    "base_model.model.model.layers.",
    "base_model.model.layers.",
    "model.language_model.layers.",
    "language_model.model.layers.",
    "model.layers.",
    "",
};

LoraConfig readLoraConfig(const std::filesystem::path &directory) {
  const std::filesystem::path configPath = directory / kLoraAdapterManifest;
  NSString *pathString = [NSString stringWithUTF8String:configPath.c_str()];
  if (!pathString) throw WeightStoreError("invalid LoRA adapter config path");
  NSError *readError = nil;
  NSData *data = [NSData dataWithContentsOfFile:pathString options:0 error:&readError];
  if (!data) {
    const char *desc = readError.localizedDescription.UTF8String;
    throw WeightStoreError("could not read LoRA adapter_config.json: " +
                           std::string(desc ? desc : "unknown error"));
  }
  NSError *parseError = nil;
  id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&parseError];
  if (![parsed isKindOfClass:[NSDictionary class]])
    throw WeightStoreError("LoRA adapter_config.json must be a JSON object");
  NSDictionary *config = static_cast<NSDictionary *>(parsed);

  id rVal = config[@"r"];
  id alphaVal = config[@"lora_alpha"];
  if (![rVal isKindOfClass:[NSNumber class]] || ![alphaVal isKindOfClass:[NSNumber class]])
    throw WeightStoreError("LoRA adapter_config.json requires numeric r and lora_alpha");

  const double rDouble = [rVal doubleValue];
  const double alpha = [alphaVal doubleValue];
  if (!std::isfinite(rDouble) || rDouble < 1.0 || rDouble > double(LORA_MAXIMUM_RANK) ||
      std::floor(rDouble) != rDouble) {
    throw WeightStoreError("LoRA rank r must be an integer in [1, " + std::to_string(LORA_MAXIMUM_RANK) + "]");
  }
  if (!std::isfinite(alpha) || alpha <= 0.0)
    throw WeightStoreError("LoRA lora_alpha must be positive and finite");

  id biasVal = config[@"bias"];
  if (biasVal && [biasVal isKindOfClass:[NSString class]] && ![[biasVal description] isEqualToString:@"none"])
    throw WeightStoreError("LoRA bias adapters are not supported");
  id loraBiasVal = config[@"lora_bias"];
  if ([loraBiasVal isKindOfClass:[NSNumber class]] && [loraBiasVal boolValue])
    throw WeightStoreError("LoRA lora_bias=true is not supported");
  id useDoraVal = config[@"use_dora"];
  if ([useDoraVal isKindOfClass:[NSNumber class]] && [useDoraVal boolValue])
    throw WeightStoreError("LoRA use_dora=true is not supported");

  const uint32_t rank = static_cast<uint32_t>(rDouble);
  id rsVal = config[@"use_rslora"];
  const bool useRsLora = [rsVal isKindOfClass:[NSNumber class]] && [rsVal boolValue];
  const double scale = useRsLora ? alpha / std::sqrt(double(rank)) : alpha / double(rank);
  return {rank, static_cast<float>(scale)};
}

std::tuple<ops::LoraDtype, uint32_t, uint64_t> parseDtype(const std::string &dtype, std::string_view name) {
  if (dtype == "BF16") return {ops::LoraDtype::BFloat16, ggml::kBF16, 2};
  if (dtype == "F16") return {ops::LoraDtype::Float16, ggml::kF16, 2};
  if (dtype == "F32") return {ops::LoraDtype::Float32, ggml::kF32, 4};
  throw WeightStoreError("unsupported LoRA dtype " + dtype + " on " + std::string(name));
}

LoraSpec specForProjection(std::string_view proj, const Qwen4ExpLayout &layout) {
  const uint32_t qOut = (layout.attentionGate ? 2u : 1u) * layout.attentionWidth;
  const uint32_t kvWidth = layout.attentionKvHeads * layout.attentionHeadDimension;
  if (proj == "q_proj") return {LoraTarget::Q, layout.hiddenSize, qOut};
  if (proj == "k_proj") return {LoraTarget::K, layout.hiddenSize, kvWidth};
  if (proj == "v_proj") return {LoraTarget::V, layout.hiddenSize, kvWidth};
  if (proj == "o_proj") return {LoraTarget::O, layout.attentionWidth, layout.hiddenSize};
  throw WeightStoreError("unsupported LoRA target projection (QSA attention only): " + std::string(proj));
}

struct ParsedTensorKey final {
  uint32_t layer = 0;
  std::string projection;
  bool isB = false;
};

std::optional<std::string_view> detectLayerPrefix(const std::vector<std::string> &names) {
  for (std::string_view prefix : kLayerPrefixes) {
    for (const std::string &name : names) {
      if (!name.starts_with(prefix)) continue;
      std::string_view rest(name);
      rest.remove_prefix(prefix.size());
      size_t digits = 0;
      while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') ++digits;
      if (digits > 0 && rest.substr(digits).starts_with(".self_attn.")) {
        return prefix;
      }
    }
  }
  return std::nullopt;
}

ParsedTensorKey parseTensorKey(const std::string &name, std::string_view prefix) {
  if (!name.starts_with(prefix))
    throw WeightStoreError("unexpected LoRA tensor name prefix: " + name);
  std::string_view rest(name);
  rest.remove_prefix(prefix.size());
  size_t digits = 0;
  while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') ++digits;
  if (!digits) throw WeightStoreError("missing layer index in LoRA tensor: " + name);

  uint32_t layer = 0;
  for (size_t i = 0; i < digits; ++i) {
    if (layer > 1'000'000u) throw WeightStoreError("layer index overflow in LoRA tensor: " + name);
    layer = layer * 10u + static_cast<uint32_t>(rest[i] - '0');
  }
  rest.remove_prefix(digits);
  constexpr std::string_view kAttn = ".self_attn.";
  if (!rest.starts_with(kAttn))
    throw WeightStoreError("unsupported non-QSA LoRA tensor: " + name);
  rest.remove_prefix(kAttn.size());

  const size_t dot = rest.find('.');
  if (dot == std::string_view::npos)
    throw WeightStoreError("malformed LoRA tensor name: " + name);
  const std::string proj(rest.substr(0, dot));
  const std::string_view suffix = rest.substr(dot);

  bool isB = false;
  if (suffix == ".lora_A.weight" || suffix == ".lora_A.default.weight") {
    isB = false;
  } else if (suffix == ".lora_B.weight" || suffix == ".lora_B.default.weight") {
    isB = true;
  } else {
    throw WeightStoreError("unsupported LoRA tensor suffix: " + name);
  }
  return {layer, proj, isB};
}

gguf::TensorRows copyRows(std::string name, const SourceTensor &tensor, uint32_t ggmlType, uint64_t elemBytes) {
  gguf::TensorRows rows;
  rows.name = std::move(name);
  rows.type = ggmlType;
  rows.offset = tensor.offset;
  rows.rows = tensor.shape[0];
  rows.rowBytes = tensor.shape[1] * elemBytes;
  rows.file = tensor.file;
  return rows;
}

gguf::Image planImage(const std::filesystem::path &directory,
                      const SafetensorsCheckpoint &checkpoint,
                      const Qwen4ExpLayout &layout) {
  const LoraConfig config = readLoraConfig(directory);
  const Qwen4ExpLayout weightsLayout = layout.weightLayout();
  const std::vector<std::string> names = checkpoint.names("");
  if (names.empty()) throw WeightStoreError("LoRA checkpoint holds no tensors");

  const std::optional<std::string_view> prefix = detectLayerPrefix(names);
  if (!prefix) throw WeightStoreError("could not detect Qwen4 layer prefix in LoRA checkpoint");

  struct RawPair {
    std::string aName;
    const SourceTensor *a = nullptr;
    std::string bName;
    const SourceTensor *b = nullptr;
    LoraSpec spec;
  };
  std::map<std::pair<uint32_t, uint8_t>, RawPair> grouped;

  for (const std::string &name : names) {
    const ParsedTensorKey key = parseTensorKey(name, *prefix);
    if (key.layer >= weightsLayout.layers || !weightsLayout.isFullAttentionLayer(key.layer)) {
      throw WeightStoreError("LoRA tensor targets non-attention layer " + std::to_string(key.layer) + ": " + name);
    }
    const LoraSpec spec = specForProjection(key.projection, weightsLayout);
    RawPair &pair = grouped[{key.layer, static_cast<uint8_t>(spec.target)}];
    pair.spec = spec;
    const SourceTensor &tensor = checkpoint.require(name);
    if (key.isB) {
      if (pair.b) throw WeightStoreError("duplicate lora_B tensor: " + name);
      pair.bName = name;
      pair.b = &tensor;
    } else {
      if (pair.a) throw WeightStoreError("duplicate lora_A tensor: " + name);
      pair.aName = name;
      pair.a = &tensor;
    }
  }

  std::vector<LoraEntryHeader> headers;
  headers.reserve(grouped.size());
  struct PairCopy {
    const RawPair *pair = nullptr;
    uint32_t ggmlType = 0;
    uint64_t elemBytes = 0;
  };
  std::vector<PairCopy> copies;
  copies.reserve(grouped.size());

  for (const auto &[mapKey, pair] : grouped) {
    if (!pair.a || !pair.b)
      throw WeightStoreError("incomplete LoRA A/B pair on layer " + std::to_string(mapKey.first));
    if (pair.a->shape.size() != 2 || pair.b->shape.size() != 2)
      throw WeightStoreError("LoRA weights must be 2D matrices: " + pair.aName);
    if (pair.a->shape[0] != config.rank || pair.a->shape[1] != pair.spec.inputWidth) {
      throw WeightStoreError("LoRA A shape mismatch on " + pair.aName + ": expected [" +
                             std::to_string(config.rank) + ", " + std::to_string(pair.spec.inputWidth) + "]");
    }
    if (pair.b->shape[0] != pair.spec.outputWidth || pair.b->shape[1] != config.rank) {
      throw WeightStoreError("LoRA B shape mismatch on " + pair.bName + ": expected [" +
                             std::to_string(pair.spec.outputWidth) + ", " + std::to_string(config.rank) + "]");
    }
    const auto [dtypeA, ggmlA, elemA] = parseDtype(pair.a->dtype, pair.aName);
    const auto [dtypeB, ggmlB, elemB] = parseDtype(pair.b->dtype, pair.bName);
    if (dtypeA != dtypeB || ggmlA != ggmlB || elemA != elemB)
      throw WeightStoreError("LoRA A and B dtypes must match on layer " + std::to_string(mapKey.first));

    headers.push_back(LoraEntryHeader{
        mapKey.first,
        mapKey.second,
        static_cast<uint8_t>(dtypeA),
        0,
        pair.spec.inputWidth,
        pair.spec.outputWidth,
        config.rank,
        config.scale,
    });
    copies.push_back({&pair, ggmlA, elemA});
  }

  gguf::Image image;
  image.name = "adapter.bin";
  image.magic = std::string(kGgufImageMagic);
  image.layer = 0;
  image.type = 0;

  const auto header = weightFileHeader(kGgufImageMagic, 0, 0);
  image.fills.push_back({0, {header.begin(), header.end()}});
  uint64_t offset = alignWeightOffset(header.size());

  const uint32_t count = static_cast<uint32_t>(headers.size());
  std::vector<uint8_t> countBytes(sizeof(count));
  std::memcpy(countBytes.data(), &count, sizeof(count));
  image.fills.push_back({offset, std::move(countBytes)});
  offset = alignWeightOffset(offset + sizeof(count));

  if (!headers.empty()) {
    const uint64_t entryBytes = headers.size() * sizeof(LoraEntryHeader);
    std::vector<uint8_t> tableBytes(entryBytes);
    std::memcpy(tableBytes.data(), headers.data(), entryBytes);
    image.fills.push_back({offset, std::move(tableBytes)});
    offset = alignWeightOffset(offset + entryBytes);
  }

  for (const PairCopy &entry : copies) {
    image.copies.push_back(
        {offset, copyRows(entry.pair->aName, *entry.pair->a, entry.ggmlType, entry.elemBytes), gguf::Conversion::None});
    offset = alignWeightOffset(offset + entry.pair->a->bytes);

    image.copies.push_back(
        {offset, copyRows(entry.pair->bName, *entry.pair->b, entry.ggmlType, entry.elemBytes), gguf::Conversion::None});
    offset = alignWeightOffset(offset + entry.pair->b->bytes);
  }

  image.bytes = offset;
  image.residentBytes = offset;
  return image;
}

} // namespace

struct Qwen4LoraFiles::Planned final {
  explicit Planned(const std::filesystem::path &directory)
      : directory(directory), checkpoint(directory) {}
  std::filesystem::path directory;
  SafetensorsCheckpoint checkpoint;
  gguf::Image image;
};

Qwen4LoraFiles::Qwen4LoraFiles(metal::MetalBackend &backend, WeightImages &images,
                               const std::filesystem::path &directory, const Qwen4ExpLayout &layout,
                               std::string imagePrefix)
    : backend_(backend), images_(images), imagePrefix_(std::move(imagePrefix)),
      planned_(std::make_shared<Planned>(directory)) {
  planned_->image = planImage(planned_->directory, planned_->checkpoint, layout);
}

WeightFile Qwen4LoraFiles::open() {
  return loadImage(backend_, images_, imagePrefix_, {planned_, &planned_->image},
                   [planned = planned_] { planned->checkpoint.checkUnchanged(); });
}

std::vector<QwenAttentionLora> readQwen4Lora(WeightFile &file, const Qwen4ExpLayout &layout) {
  const Qwen4ExpLayout weightsLayout = layout.weightLayout();
  std::vector<QwenAttentionLora> layers(weightsLayout.layers);

  const std::span<const uint8_t> countSpan = file.read(sizeof(uint32_t), "lora-count");
  uint32_t count = 0;
  std::memcpy(&count, countSpan.data(), sizeof(count));

  if (count) {
    const std::span<const uint8_t> entriesSpan =
        file.read(uint64_t{count} * sizeof(LoraEntryHeader), "lora-entries");
    std::vector<LoraEntryHeader> entries(count);
    std::memcpy(entries.data(), entriesSpan.data(), entriesSpan.size());

    for (const LoraEntryHeader &entry : entries) {
      if (entry.layer >= weightsLayout.layers || !weightsLayout.isFullAttentionLayer(entry.layer))
        throw WeightStoreError("invalid LoRA entry layer");
      const ops::LoraDtype dtype = static_cast<ops::LoraDtype>(entry.dtype);
      const uint64_t elemBytes = ops::loraElementBytes(dtype);
      const uint64_t aBytes = uint64_t{entry.rank} * entry.inputWidth * elemBytes;
      const uint64_t bBytes = uint64_t{entry.outputWidth} * entry.rank * elemBytes;
      ops::LoraAdapter adapter{
          file.section(aBytes, "lora-a"),
          file.section(bBytes, "lora-b"),
          entry.inputWidth,
          entry.outputWidth,
          entry.rank,
          entry.scale,
          dtype,
      };
      if (!adapter.valid()) throw WeightStoreError("loaded invalid LoRA adapter section");

      QwenAttentionLora &dst = layers[entry.layer];
      switch (static_cast<LoraTarget>(entry.target)) {
      case LoraTarget::Q: dst.q = std::move(adapter); break;
      case LoraTarget::K: dst.k = std::move(adapter); break;
      case LoraTarget::V: dst.v = std::move(adapter); break;
      case LoraTarget::O: dst.o = std::move(adapter); break;
      }
    }
  }
  file.finish();
  return layers;
}

uint64_t qwen4LoraImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  return planImage(directory, checkpoint, layout).bytes;
}

} // namespace splash::model
