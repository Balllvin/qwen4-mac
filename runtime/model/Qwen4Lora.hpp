#pragma once

#include "metal/MetalBackend.hpp"
#include "model/QwenTarget.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

struct Qwen4ExpLayout;

inline constexpr std::string_view kLoraAdapterManifest = "adapter_config.json";
inline constexpr std::string_view kLoraAdapterWeights = "adapter_model.safetensors";

// A QSA PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors),
// validated against `layout` and packed lossless into WeightImages (`lora/`).
class Qwen4LoraFiles final {
public:
  Qwen4LoraFiles(metal::MetalBackend &backend, WeightImages &images,
                 const std::filesystem::path &directory, const Qwen4ExpLayout &layout,
                 std::string imagePrefix = "lora/");
  [[nodiscard]] WeightFile open();

private:
  struct Planned;
  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::string imagePrefix_;
  std::shared_ptr<Planned> planned_;
};

// Reads the packed LoRA image of `layout` (weightLayout().layers entries).
[[nodiscard]] std::vector<QwenAttentionLora> readQwen4Lora(WeightFile &file, const Qwen4ExpLayout &layout);

// The resident bytes the adapter's image holds in `layout`.
[[nodiscard]] uint64_t qwen4LoraImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout);

} // namespace splash::model
