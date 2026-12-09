#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

enum class LoraDtype : uint8_t {
  BFloat16 = 0,
  Float16 = 1,
  Float32 = 2,
};

[[nodiscard]] constexpr uint64_t loraElementBytes(LoraDtype dtype) noexcept {
  return dtype == LoraDtype::Float32 ? 4 : 2;
}

struct LoraAdapter final {
  metal::MetalBuffer a;
  metal::MetalBuffer b;
  uint32_t inputWidth = 0;
  uint32_t outputWidth = 0;
  uint32_t rank = 0;
  float scale = 0.0F;
  LoraDtype dtype = LoraDtype::BFloat16;
  // False: B stored as [outputWidth, rank]. True: B stored as [rank, outputWidth].
  bool bTransposed = false;

  [[nodiscard]] bool valid() const noexcept;
};

struct LoraBatchEntry final {
  const LoraAdapter *adapter = nullptr;
  uint32_t outputOffset = 0;
};

// Accumulates exact BF16/FP16/F32 LoRA updates into plain bf16 `output` rows:
//   output[row, outputOffset : outputOffset + outputWidth] +=
//       scale * ((input[row, 0 : inputWidth] @ A^T) @ B^T)
// `scratch` holds at least rows * rank float32 values (or rows * sum(ranks)
// for addBatch).
struct Lora final {
  static void add(metal::CommandGraph &graph,
                  const metal::MetalBuffer &input,
                  const metal::MetalBuffer &output,
                  const metal::MetalBuffer &scratch,
                  const LoraAdapter &adapter,
                  uint32_t rows,
                  uint32_t inputStride,
                  uint32_t outputStride,
                  uint32_t outputOffset = 0);

  // Fuses up to LORA_MAXIMUM_BATCH (3) adapters sharing `input` (e.g., Q+K+V)
  // and writing to distinct slices of `output`.
  static void addBatch(metal::CommandGraph &graph,
                       const metal::MetalBuffer &input,
                       const metal::MetalBuffer &output,
                       const metal::MetalBuffer &scratch,
                       std::span<const LoraBatchEntry> entries,
                       uint32_t rows,
                       uint32_t inputStride,
                       uint32_t outputStride);
};

} // namespace splash::ops
