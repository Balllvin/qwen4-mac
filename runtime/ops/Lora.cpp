#include "ops/Lora.hpp"

#include "metal/abi/Lora.h"
#include "ops/BufferExtent.hpp"

#include <array>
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

void validateAdapterBounds(const metal::MetalBuffer &input,
                           const metal::MetalBuffer &output,
                           const LoraAdapter &adapter,
                           uint32_t rows,
                           uint32_t inputStride,
                           uint32_t outputStride,
                           uint32_t outputOffset) {
  if (!adapter.valid()) throw std::invalid_argument("invalid LoRA adapter");
  if (inputStride < adapter.inputWidth) throw std::invalid_argument("LoRA input stride smaller than inputWidth");
  if (uint64_t{outputOffset} + adapter.outputWidth > outputStride)
    throw std::invalid_argument("LoRA output slice exceeds output stride");

  const uint64_t elemBytes = loraElementBytes(adapter.dtype);
  requireBytes(adapter.a, uint64_t{adapter.rank} * adapter.inputWidth * elemBytes, "LoRA A weights");
  requireBytes(adapter.b, uint64_t{adapter.outputWidth} * adapter.rank * elemBytes, "LoRA B weights");
  requireBytes(input, (uint64_t{rows - 1} * inputStride + adapter.inputWidth) * 2, "LoRA input");
  requireBytes(output, (uint64_t{rows - 1} * outputStride + outputOffset + adapter.outputWidth) * 2, "LoRA output");
}

uint32_t ceilDiv(uint32_t a, uint32_t b) noexcept {
  return (a + b - 1u) / b;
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
  validateAdapterBounds(input, output, adapter, rows, inputStride, outputStride, outputOffset);
  requireBytes(scratch, uint64_t{rows} * adapter.rank * sizeof(float), "LoRA scratch");

  const LoraParams params{rows,         adapter.inputWidth, adapter.outputWidth, adapter.rank,
                          inputStride,  outputStride,       outputOffset,        adapter.scale};
  const std::string suffix = dtypeSuffix(adapter.dtype);

  if (rows <= 128u) {
    graph.add("lora_project_a_small_" + suffix, {input, adapter.a, scratch}, params,
              {ceilDiv(adapter.rank, 2u), ceilDiv(rows, 8u), 1}, {128, 1, 1});
  } else {
    graph.add("lora_project_a_m32n32_" + suffix, {input, adapter.a, scratch}, params,
              {ceilDiv(adapter.rank, 32u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
  }
  graph.alternate("lora_project_a_small_" + suffix);
  graph.alternate("lora_project_a_" + suffix);
  graph.alternate("lora_project_a_m32n32_" + suffix);

  if (adapter.bTransposed) {
    if (rows <= 16u) {
      graph.add("lora_add_b_t_small_" + suffix, {scratch, adapter.b, output}, params,
                {ceilDiv(adapter.outputWidth, 32u), ceilDiv(rows, 8u), 1}, {128, 1, 1});
    } else {
      graph.add("lora_add_b_t_" + suffix, {scratch, adapter.b, output}, params,
                {ceilDiv(adapter.outputWidth, 64u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
    }
    graph.alternate("lora_add_b_t_small_" + suffix);
    graph.alternate("lora_add_b_t_" + suffix);
  } else {
    if (rows <= 16u) {
      graph.add("lora_add_b_small_" + suffix, {scratch, adapter.b, output}, params,
                {ceilDiv(adapter.outputWidth, 32u), ceilDiv(rows, 8u), 1}, {128, 1, 1});
    } else if (adapter.outputWidth >= 1024u && rows >= 64u) {
      graph.add("lora_add_b_m32n64_" + suffix, {scratch, adapter.b, output}, params,
                {ceilDiv(adapter.outputWidth, 64u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
    } else {
      graph.add("lora_add_b_" + suffix, {scratch, adapter.b, output}, params,
                {ceilDiv(adapter.outputWidth, 32u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
    }
    graph.alternate("lora_add_b_small_" + suffix);
    graph.alternate("lora_add_b_" + suffix);
    graph.alternate("lora_add_b_m32n64_" + suffix);
  }
}

void Lora::addBatch(metal::CommandGraph &graph, const metal::MetalBuffer &input, const metal::MetalBuffer &output,
                    const metal::MetalBuffer &scratch, std::span<const LoraBatchEntry> entries, uint32_t rows,
                    uint32_t inputStride, uint32_t outputStride) {
  if (!rows || entries.empty()) return;

  std::array<LoraBatchEntry, LORA_MAXIMUM_BATCH> active{};
  uint32_t count = 0;
  for (const LoraBatchEntry &entry : entries) {
    if (!entry.adapter) continue;
    if (count >= LORA_MAXIMUM_BATCH)
      throw std::invalid_argument("LoRA batch exceeds maximum adapter count");
    active[count++] = entry;
  }
  if (!count) return;
  if (count == 1u) {
    Lora::add(graph, input, output, scratch, *active[0].adapter, rows, inputStride, outputStride,
              active[0].outputOffset);
    return;
  }

  const uint32_t commonInputWidth = active[0].adapter->inputWidth;
  const LoraDtype commonDtype = active[0].adapter->dtype;
  const bool commonTransposed = active[0].adapter->bTransposed;
  bool homogeneous = true;
  uint32_t totalRank = 0;

  for (uint32_t i = 0; i < count; ++i) {
    const LoraAdapter &adapter = *active[i].adapter;
    validateAdapterBounds(input, output, adapter, rows, inputStride, outputStride, active[i].outputOffset);
    if (adapter.inputWidth != commonInputWidth)
      throw std::invalid_argument("LoRA batch adapters must share inputWidth");
    if (adapter.dtype != commonDtype || adapter.bTransposed != commonTransposed) homogeneous = false;
    totalRank += adapter.rank;
  }
  requireBytes(scratch, uint64_t{rows} * totalRank * sizeof(float), "LoRA batch scratch");

  if (!homogeneous) {
    for (uint32_t i = 0; i < count; ++i) {
      Lora::add(graph, input, output, scratch, *active[i].adapter, rows, inputStride, outputStride,
                active[i].outputOffset);
    }
    return;
  }

  LoraBatchParams params{};
  params.rows = rows;
  params.input_width = commonInputWidth;
  params.input_stride = inputStride;
  params.output_stride = outputStride;
  params.total_rank = totalRank;
  params.count = count;

  uint32_t rankOffset = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const LoraAdapter &adapter = *active[i].adapter;
    params.slices[i] = LoraBatchSlice{
        adapter.outputWidth,
        adapter.rank,
        rankOffset,
        active[i].outputOffset,
        adapter.scale,
        0u,
    };
    rankOffset += adapter.rank;
  }

  const metal::MetalBuffer &a0 = active[0].adapter->a;
  const metal::MetalBuffer &a1 = active[1].adapter->a;
  const metal::MetalBuffer &a2 = count > 2u ? active[2].adapter->a : a0;
  const metal::MetalBuffer &b0 = active[0].adapter->b;
  const metal::MetalBuffer &b1 = active[1].adapter->b;
  const metal::MetalBuffer &b2 = count > 2u ? active[2].adapter->b : b0;
  const std::string suffix = dtypeSuffix(commonDtype);

  if (rows <= 128u) {
    graph.add("lora_project_a_batch_small_" + suffix, {input, a0, a1, a2, scratch}, params,
              {ceilDiv(totalRank, 2u), ceilDiv(rows, 8u), 1}, {128, 1, 1});
  } else {
    graph.add("lora_project_a_batch_m32n32_" + suffix, {input, a0, a1, a2, scratch}, params,
              {ceilDiv(totalRank, 32u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
  }
  graph.alternate("lora_project_a_batch_small_" + suffix);
  graph.alternate("lora_project_a_batch_m32n32_" + suffix);

  auto sumTiles = [&](uint32_t tileN) {
    uint32_t total = 0;
    for (uint32_t i = 0; i < count; ++i) total += ceilDiv(active[i].adapter->outputWidth, tileN);
    return total;
  };

  if (commonTransposed) {
    if (rows <= 16u) {
      graph.add("lora_add_b_t_batch_small_" + suffix, {scratch, b0, b1, b2, output}, params,
                {sumTiles(32u), ceilDiv(rows, 8u), 1}, {128, 1, 1});
    } else {
      graph.add("lora_add_b_t_batch_m32n64_" + suffix, {scratch, b0, b1, b2, output}, params,
                {sumTiles(64u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
    }
    graph.alternate("lora_add_b_t_batch_small_" + suffix);
    graph.alternate("lora_add_b_t_batch_m32n64_" + suffix);
  } else {
    if (rows <= 16u) {
      graph.add("lora_add_b_batch_small_" + suffix, {scratch, b0, b1, b2, output}, params,
                {sumTiles(32u), ceilDiv(rows, 8u), 1}, {128, 1, 1});
    } else {
      graph.add("lora_add_b_batch_m32n64_" + suffix, {scratch, b0, b1, b2, output}, params,
                {sumTiles(64u), ceilDiv(rows, 32u), 1}, {128, 1, 1});
    }
    graph.alternate("lora_add_b_batch_small_" + suffix);
    graph.alternate("lora_add_b_batch_m32n64_" + suffix);
  }
}

} // namespace splash::ops
