#include "ops/Lora.hpp"

#include "metal/abi/Lora.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

const char *dtypeSuffix(LoraDtype dtype) {
  switch (dtype) {
  case LoraDtype::BFloat16: return "bf16";
  case LoraDtype::Float16: return "f16";
  case LoraDtype::Float32: return "f32";
  }
  throw std::invalid_argument("unsupported LoRA weight dtype");
}

} // namespace

bool LoraAdapter::valid() const noexcept {
  return a && b && inputWidth && outputWidth && rank && rank <= LORA_MAXIMUM_RANK &&
         a.sizeBytes() >= uint64_t{rank} * inputWidth * loraElementBytes(dtype) &&
         b.sizeBytes() >= uint64_t{outputWidth} * rank * loraElementBytes(dtype);
}

void Lora::add(metal::CommandGraph &graph, const metal::MetalBuffer &input, const metal::MetalBuffer &output,
               const metal::MetalBuffer &scratch, const LoraAdapter &adapter, uint32_t rows, uint32_t inputStride,
               uint32_t outputStride, uint32_t outputOffset) {
  if (!rows) return;
  if (!adapter.valid()) throw std::invalid_argument("invalid LoRA adapter");
  if (inputStride < adapter.inputWidth) throw std::invalid_argument("LoRA input stride smaller than inputWidth");
  if (uint64_t{outputOffset} + adapter.outputWidth > outputStride)
    throw std::invalid_argument("LoRA output slice exceeds output stride");

  const uint64_t elemBytes = loraElementBytes(adapter.dtype);
  requireBytes(adapter.a, uint64_t{adapter.rank} * adapter.inputWidth * elemBytes, "LoRA A weights");
  requireBytes(adapter.b, uint64_t{adapter.outputWidth} * adapter.rank * elemBytes, "LoRA B weights");
  requireBytes(input, (uint64_t{rows - 1} * inputStride + adapter.inputWidth) * 2, "LoRA input");
  requireBytes(output, (uint64_t{rows - 1} * outputStride + outputOffset + adapter.outputWidth) * 2, "LoRA output");
  requireBytes(scratch, uint64_t{rows} * adapter.rank * sizeof(float), "LoRA scratch");

  const LoraParams params{rows,         adapter.inputWidth, adapter.outputWidth, adapter.rank,
                          inputStride,  outputStride,       outputOffset,        adapter.scale};
  const char *suffix = dtypeSuffix(adapter.dtype);

  graph.add(std::string("lora_project_a_") + suffix, {input, adapter.a, scratch}, params,
            {adapter.rank, rows, 1}, {128, 1, 1});
  graph.add(std::string("lora_add_b_") + suffix, {scratch, adapter.b, output}, params,
            {(adapter.outputWidth + 255u) / 256u, rows, 1}, {256, 1, 1});
}

} // namespace splash::ops
