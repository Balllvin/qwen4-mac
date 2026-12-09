#include "metal/abi/Lora.h"

#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kLoraProjectAThreads = 128;
constant constexpr uint kLoraProjectASimdgroups = kLoraProjectAThreads / 32;

template <typename WeightT>
inline void lora_project_a_impl(device const bfloat *input,
                                device const WeightT *a,
                                device float *hidden,
                                constant LoraParams &p,
                                uint2 group,
                                uint tid,
                                uint lane,
                                uint sg,
                                threadgroup float *partials) {
  const uint r = group.x;
  const uint row = group.y;
  if (row >= p.rows || r >= p.rank) return;

  device const bfloat *x = input + ulong(row) * p.input_stride;
  device const WeightT *w = a + ulong(r) * p.input_width;
  float sum = 0.0f;
  for (uint k = tid; k < p.input_width; k += kLoraProjectAThreads) {
    sum += float(x[k]) * float(w[k]);
  }
  sum = simd_sum(sum);
  if (lane == 0) partials[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < kLoraProjectASimdgroups; ++i) total += partials[i];
    hidden[ulong(row) * p.rank + r] = total;
  }
}

template <typename WeightT>
inline void lora_add_b_impl(device const float *hidden,
                            device const WeightT *b,
                            device bfloat *output,
                            constant LoraParams &p,
                            uint2 group,
                            uint tid,
                            threadgroup float *h) {
  const uint row = group.y;
  if (row >= p.rows) return;
  if (tid < p.rank) {
    h[tid] = hidden[ulong(row) * p.rank + tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col = group.x * 256u + tid;
  if (col >= p.output_width) return;

  device const WeightT *w = b + ulong(col) * p.rank;
  float acc = 0.0f;
  for (uint r = 0; r < p.rank; ++r) {
    acc += h[r] * float(w[r]);
  }
  const ulong out_idx = ulong(row) * p.output_stride + p.output_offset + col;
  output[out_idx] = bfloat(float(output[out_idx]) + p.scale * acc);
}

} // namespace

#define LORA_KERNELS(Suffix, WeightT)                                          \
  kernel void lora_project_a_##Suffix(                                         \
      device const bfloat *input [[buffer(0)]],                                \
      device const WeightT *a [[buffer(1)]],                                   \
      device float *hidden [[buffer(2)]],                                      \
      constant LoraParams &p [[buffer(3)]],                                    \
      uint2 group [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup float partials[kLoraProjectASimdgroups];                       \
    lora_project_a_impl(input, a, hidden, p, group, tid, lane, sg, partials);  \
  }                                                                            \
  kernel void lora_add_b_##Suffix(                                             \
      device const float *hidden [[buffer(0)]],                                \
      device const WeightT *b [[buffer(1)]],                                   \
      device bfloat *output [[buffer(2)]],                                     \
      constant LoraParams &p [[buffer(3)]],                                    \
      uint2 group [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]]) {                              \
    threadgroup float h[LORA_MAXIMUM_RANK];                                    \
    lora_add_b_impl(hidden, b, output, p, group, tid, h);                      \
  }

LORA_KERNELS(bf16, bfloat)
LORA_KERNELS(f16, half)
LORA_KERNELS(f32, float)

#undef LORA_KERNELS
