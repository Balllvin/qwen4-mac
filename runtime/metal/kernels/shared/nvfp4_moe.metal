// Dedicated Native W4A16_NVFP4 MoE kernels (no GGUF format switch, no TG pair LUT, no LUT barriers, inline FmtNVFP4).
#pragma clang fp reassociate(off)
#include "metal/abi/KernelABI.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/moe_gguf_expert_tile.h"
#include "metal/kernels/common/quant_formats.h"

#include <metal_stdlib>
using namespace metal;

namespace {

constant bool kNvfp4MoeColumnTiles = true;

struct Nvfp4ColumnRows {
  device bfloat *row[GGUF_COLUMN_ROWS];
};

template <uint Shared>
inline MoeGgufSegment nvfp4_segment(uint expert, uint experts, uint input_size, uint output_size,
                                    device const uint *slots, constant ulong *chunks, uint floor_slots,
                                    uint chunk_slots, uint projection, device uchar *shared_w0,
                                    device uchar *shared_w1, device uchar *shared_meta) {
  const uint slice = moe_shared_slice(expert, experts);
  if (slice < Shared) {
    constant QuantFormat &f = kQuantFormats[GGUF_FMT_NVFP4];
    return moe_gguf_planes(f, GGUF_FMT_NVFP4, shared_w0, shared_w1, shared_meta, ulong(slice) * output_size,
                           input_size / 32);
  }
  constant QuantFormat &f = kQuantFormats[GGUF_FMT_NVFP4];
  const MoeExpertChunk c = moe_expert_chunk(chunks, floor_slots, chunk_slots, slots[expert], projection);
  return moe_gguf_planes(f, GGUF_FMT_NVFP4, c.w0, c.w1, c.meta, ulong(c.local) * output_size, input_size / 32);
}

__attribute__((noinline)) void nvfp4_moe_down_column(device const bfloat *x, uint rows, uint K, MoeGgufSegment s,
                                                     uint column, uint g_begin, uint g_end,
                                                     thread float (&sums)[GGUF_COLUMN_ROWS]) {
  column_dot<FmtNVFP4, GGUF_COLUMN_ROWS>(x, rows, K, s.w0, s.w1, s.meta, column, g_begin, g_end, nullptr, sums);
}

__attribute__((noinline)) void nvfp4_moe_gate_up_column(Nvfp4ColumnRows x, uint rows, uint K, MoeGgufSegment s,
                                                        uint column, uint g_begin, uint g_end,
                                                        thread float (&sums)[GGUF_COLUMN_ROWS]) {
  column_dot_rows<FmtNVFP4, GGUF_COLUMN_ROWS>([&](uint r) { return x.row[r]; }, rows, K, s.w0, s.w1, s.meta, column,
                                              g_begin, g_end, nullptr, sums);
}

template <ushort R, bool Partial>
__attribute__((noinline)) void nvfp4_gate_up_staged(device bfloat *x, MoeGgufSegment s, float scale, uint K,
                                                    uint origin, threadgroup half *my, uint simd_lane,
                                                    uint step_begin, uint step_end) {
  auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
  gguf_zero(acc);
  staged_accumulate<FmtNVFP4, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, s.w0, s.w1, s.meta, K, origin, my,
                                                                        nullptr, simd_lane, step_begin, step_end,
                                                                        step_begin, acc);
  if constexpr (Partial) {
    gguf_elements(acc, [&](uint row, uint column, float v) {
      reinterpret_cast<threadgroup float *>(my)[row * GGUF_STAGED_COLUMNS + column] = v;
    });
  } else {
    gguf_elements(acc, [&](uint row, uint column, float v) {
      reinterpret_cast<threadgroup bfloat *>(my)[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
  }
}

template <ushort Rows, uint Shared, ushort Partitions>
inline void nvfp4_moe_down_impl(device bfloat *input, device const MoeTileDescriptor *tiles,
                                device const uint *tile_count, device uchar *sw0, device uchar *sw1,
                                device uchar *smeta, device bfloat *output, device const uint *slots,
                                device const float *expert_scales, constant MoeGgufExpertParams &p,
                                constant ulong *chunks, uint2 group, uint simd_lane, uint simd_group,
                                threadgroup half *stage) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      nvfp4_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, slots, chunks,
                            p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint half_index = simd_group % 2;
  const uint partition = simd_group / 2;
  const uint origin = group.x * GGUF_TILE_COLUMNS + half_index * GGUF_STAGED_COLUMNS;
  const uint steps = p.input_size / GGUF_STAGED_STEP;
  const uint first = moe_partition_first(steps, partition, Partitions);
  const uint last = moe_partition_first(steps, partition + 1, Partitions);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup float *parked = reinterpret_cast<threadgroup float *>(my);

  if (kNvfp4MoeColumnTiles && moe_column_tile(tiles, t)) {
    float sums[GGUF_COLUMN_ROWS];
    nvfp4_moe_down_column(x, tile.rows, p.input_size, s, origin + simd_lane, first, last, sums);
    if constexpr (Partitions > 1) {
      for (uint row = 0; row < tile.rows; ++row) parked[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (partition == 0)
        for (uint row = 0; row < tile.rows; ++row)
          output[out + ulong(row) * p.output_size + origin + simd_lane] =
              bfloat(moe_partition_total<Partitions>(stage, half_index, row, simd_lane) * scale);
      return;
    }
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }

  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate<FmtNVFP4, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        x, s.w0, s.w1, s.meta, p.input_size, origin, my, nullptr, simd_lane, first, last, first, acc);
    if constexpr (Partitions > 1) {
      static_assert(R * GGUF_STAGED_COLUMNS * sizeof(float) <= kStagedSimdgroupStage * sizeof(half),
                    "a partition's sums fit its stage");
      gguf_elements(acc, [&](uint row, uint column, float v) { parked[row * GGUF_STAGED_COLUMNS + column] = v; });
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (partition == 0)
        for (uint row = 0; row < tile.rows; ++row)
          output[out + ulong(row) * p.output_size + origin + simd_lane] =
              bfloat(moe_partition_total<Partitions>(stage, half_index, row, simd_lane) * scale);
      return;
    }
    if (tile.rows == R) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        output[out + ulong(row) * p.output_size + origin + column] = bfloat(v * scale);
      });
      return;
    }
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the sums fit a stage");
    threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      park[row * GGUF_STAGED_COLUMNS + column] = bfloat(v * scale);
    });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = park[row * GGUF_STAGED_COLUMNS + simd_lane];
  };
  moe_live_rows<Rows>(tile.rows, run);
}

} // namespace

struct Nvfp4MoeSiluGate {
  static float value(float up, float gate) { return up * splash_silu(gate); }
};

template <ushort Rows, uint Shared, ushort Partitions>
kernel void nvfp4_moe_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                           device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                           device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                           device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                           device const float *expert_scales [[buffer(8)]],
                           constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[Partitions * kStagedStages];
  nvfp4_moe_down_impl<Rows, Shared, Partitions>(input, tiles, tile_count, sw0, sw1, smeta, output, slots, expert_scales,
                                                p, chunks, group, simd_lane, simd_group, stage);
}

using Nvfp4MoeDownKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                device uchar *, device uchar *, device bfloat *, device const uint *,
                                device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2, uint,
                                uint);

#define NVFP4_MOE_DOWN_INST(HostName, Rows, Shared, Partitions) \
  template [[host_name(HostName)]] kernel Nvfp4MoeDownKernel nvfp4_moe_down<Rows, Shared, Partitions>;

NVFP4_MOE_DOWN_INST("nvfp4_moe_m8_down", 8, 1, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m16_down", 16, 1, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m32_down", 32, 1, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m64_down", 64, 1, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m8_down_s0", 8, 0, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m16_down_s0", 16, 0, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m32_down_s0", 32, 0, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m64_down_s0", 64, 0, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m8_down_s2", 8, 2, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m16_down_s2", 16, 2, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m32_down_s2", 32, 2, 1)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m8k2_down", 8, 1, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m16k2_down", 16, 1, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m32k2_down", 32, 1, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m8k2_down_s0", 8, 0, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m16k2_down_s0", 16, 0, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m32k2_down_s0", 32, 0, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m8k2_down_s2", 8, 2, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m16k2_down_s2", 16, 2, 2)
NVFP4_MOE_DOWN_INST("nvfp4_moe_m32k2_down_s2", 32, 2, 2)

template <ushort Rows, uint Shared, class Gate, ushort Partitions>
kernel void nvfp4_moe_gate_up(device bfloat *input [[buffer(0)]],
                              device const MoeTileDescriptor *tiles [[buffer(1)]],
                              device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                              device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                              device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                              device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                              device const uint *slots [[buffer(10)]],
                              device const float *expert_scales [[buffer(11)]],
                              device const uint *grouped_routes [[buffer(12)]],
                              constant MoeGgufGateUpParams &p [[buffer(13)]],
                              constant ulong *chunks [[buffer(14)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint simd_lane [[thread_index_in_simdgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[Partitions * kStagedStages];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const bool up = simd_group % 2 == 1;
  const uint partition = simd_group / 2;
  const MoeGgufSegment s =
      nvfp4_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, slots, chunks, p.floor_slots,
                            p.chunk_slots, up ? 1 : 0, up ? usw0 : gsw0, up ? usw1 : gsw1, up ? usmeta : gsmeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const uint K = p.input_size, N = p.output_size;
  const uint steps = K / GGUF_STAGED_STEP;
  const uint first = moe_partition_first(steps, partition, Partitions);
  const uint last = moe_partition_first(steps, partition + 1, Partitions);
  const auto input_row = [&](uint row) -> uint {
    return p.input_rows ? grouped_routes[tile.first_row + row] / p.routes_per_row : tile.first_row + row;
  };
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  const auto finish_partitions = [&](auto at) {
    if (simd_group != 0) return;
    const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
    for (uint row = 0; row < tile.rows; ++row) {
      const uint r = at(row);
      const float gate_sum = moe_partition_total<Partitions>(stage, 0, r, simd_lane);
      const float up_sum = moe_partition_total<Partitions>(stage, 1, r, simd_lane);
      output[out + ulong(row) * N + origin + simd_lane] =
          bfloat(Gate::value(float(bfloat(up_sum * up_scale)), float(bfloat(gate_sum * scale))));
    }
  };
  if (kNvfp4MoeColumnTiles && moe_column_tile(tiles, t)) {
    Nvfp4ColumnRows x;
    for (uint row = 0; row < GGUF_COLUMN_ROWS; ++row)
      x.row[row] = input + ulong(input_row(min(row, tile.rows - 1))) * K;
    float sums[GGUF_COLUMN_ROWS];
    nvfp4_moe_gate_up_column(x, tile.rows, K, s, origin + simd_lane, first, last, sums);
    if constexpr (Partitions > 1) {
      for (uint row = 0; row < tile.rows; ++row)
        reinterpret_cast<threadgroup float *>(my)[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      finish_partitions([](uint row) { return row; });
    } else {
      if (!up)
        for (uint row = 0; row < tile.rows; ++row)
          gate[row * GGUF_STAGED_COLUMNS + simd_lane] = bfloat(sums[row] * scale);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (up)
        for (uint row = 0; row < tile.rows; ++row)
          output[out + ulong(row) * N + origin + simd_lane] = bfloat(Gate::value(
              float(bfloat(sums[row] * scale)), float(gate[row * GGUF_STAGED_COLUMNS + simd_lane])));
    }
    return;
  }
  device bfloat *x = input + (p.input_rows ? 0 : ulong(tile.first_row) * K);
  const auto at = [&](uint row) { return p.input_rows ? input_row(row) : row; };
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the gate fits a stage");
    nvfp4_gate_up_staged<R, (Partitions > 1)>(x, s, scale, K, origin, my, simd_lane, first, last);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Partitions > 1) {
      static_assert(R * GGUF_STAGED_COLUMNS * sizeof(float) <= kStagedSimdgroupStage * sizeof(half),
                    "a partition's fp32 sums fit a stage");
      finish_partitions(at);
    } else if (up) {
      threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = bfloat(Gate::value(
            float(park[at(row) * GGUF_STAGED_COLUMNS + simd_lane]),
            float(gate[at(row) * GGUF_STAGED_COLUMNS + simd_lane])));
    }
  };
  if (p.input_rows)
    moe_live_rows<(Rows > MOE_NARROW_ROWS ? Rows : MOE_NARROW_ROWS)>(p.input_rows, run);
  else
    moe_live_rows<Rows>(tile.rows, run);
}

using Nvfp4MoeGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                  device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                  device uchar *, device bfloat *, device const uint *, device const float *,
                                  device const uint *, constant MoeGgufGateUpParams &, constant ulong *, uint2, uint,
                                  uint);

#define NVFP4_MOE_GATE_UP_INST(HostName, Rows, Shared, Gate, Partitions) \
  template [[host_name(HostName)]] kernel Nvfp4MoeGateUpKernel         \
      nvfp4_moe_gate_up<Rows, Shared, Gate, Partitions>;

NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m8_gate_up", 8, 1, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m16_gate_up", 16, 1, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m32_gate_up", 32, 1, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m64_gate_up", 64, 1, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m8_gate_up_s0", 8, 0, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m16_gate_up_s0", 16, 0, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m32_gate_up_s0", 32, 0, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m64_gate_up_s0", 64, 0, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m8_gate_up_s2", 8, 2, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m16_gate_up_s2", 16, 2, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m32_gate_up_s2", 32, 2, Nvfp4MoeSiluGate, 1)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m8k2_gate_up", 8, 1, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m16k2_gate_up", 16, 1, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m32k2_gate_up", 32, 1, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m8k2_gate_up_s0", 8, 0, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m16k2_gate_up_s0", 16, 0, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m32k2_gate_up_s0", 32, 0, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m8k2_gate_up_s2", 8, 2, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m16k2_gate_up_s2", 16, 2, Nvfp4MoeSiluGate, 2)
NVFP4_MOE_GATE_UP_INST("nvfp4_moe_m32k2_gate_up_s2", 32, 2, Nvfp4MoeSiluGate, 2)
