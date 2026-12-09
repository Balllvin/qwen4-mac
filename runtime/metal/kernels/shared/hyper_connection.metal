#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h, the Qwen4 architecture's:
// model/Qwen4Exp.hpp). The residual streams are fp32 [rows][streams][hidden];
// the projections between these kernels read and write bf16 rows.

// Writes the lane's two values of span `span` of row `row` into the row's
// 8-row tile of the Table16 table the register-tile projection reading the
// rows takes (gguf_sg::Table16, as decode_linear_gguf_prepare writes it).
inline void hyper_table16_write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                                uint lane, bfloat a, bfloat b) {
  gguf_sg::Table16::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
                          sums + ulong(row / gguf_sg::kRows) * gguf_sg::Table16::sums_per_tile(width), width,
                          span, row % gguf_sg::kRows, lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and, when
// it injects, the injection weights 2 sigmoid(inject(normalized) / streams) of
// the block's output into each stream. Its kernels are compiled for kStreams
// streams of kNormHidden values, a kernel pair for each width of
// HYPER_CONNECTION_NORM_WIDTHS, as a thread holds kNormValues of each stream.
// Each takes every load of a pass before the pass's arithmetic: at decode's few
// rows, a threadgroup per row that waits on each load in turn runs
// latency-bound. The two sum alike, so a row's output and weights are bit for
// bit the same whichever of them runs it. They write no table: a register-tile
// down projection prepares its own (decode_linear_gguf_prepare, a simdgroup per
// span and row over the whole GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one core,
// which costs 1.5 to 5.2 us per mix more than the plain norm and that
// preparation.
//
// A combining pair (kCombines, hyper_connection_combine_norm_*) first adds the
// block output before the mix into the streams, as hyper_connection_combine
// does, by the injection weights the mix before wrote, and stores the streams
// it then normalizes: a combine of its own took 2.2 us a mix at 16 rows on a
// 16-core M5 Pro, nearly all of it its dispatch. A row's threads read those
// weights before any of them writes the mix's own.

// A stream value after the combine of a block's output `branch` by the
// stream's injection weight.
inline float hyper_combined(float x, float branch, float weight) { return x + branch * weight; }

// Prefill's rows, and a mix that injects nothing: a threadgroup of
// kRowThreads threads per row; each thread holds its values of every stream.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_loaded_row(device float *streams, device const float *norm, device const float *inject,
                                  device bfloat *normalized, device float *weights, device const bfloat *branch,
                                  constant HyperConnectionParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
#pragma clang fp reassociate(off)
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  static_assert(kNormValues % 2 == 0, "a thread's values per stream are even");
  constexpr uint kVec = (kNormValues % 4 == 0) ? 4 : 2;
  constexpr uint kChunks = kNormValues / kVec;
  using FloatV = vec<float, kVec>;
  using BFloatV = vec<bfloat, kVec>;
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  FloatV xs[kStreams][kChunks];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kChunks; ++i)
      xs[s][i] = *reinterpret_cast<device const FloatV *>(x + s * kNormHidden + (i * kRowThreads + tid) * kVec);
  if (kCombines) {
    FloatV b[kChunks];
    for (uint i = 0; i < kChunks; ++i) {
      const uint col = (i * kRowThreads + tid) * kVec;
      b[i] = FloatV(*reinterpret_cast<device const BFloatV *>(branch + ulong(row) * kNormHidden + col));
    }
    float w[kStreams];
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s)
      for (uint i = 0; i < kChunks; ++i) {
        const uint c = s * kNormHidden + (i * kRowThreads + tid) * kVec;
        for (uint k = 0; k < kVec; ++k) xs[s][i][k] = hyper_combined(xs[s][i][k], b[i][k], w[s]);
        *reinterpret_cast<device FloatV *>(x + c) = xs[s][i];
      }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kChunks; ++i)
      for (uint k = 0; k < kVec; ++k) sums[s] += xs[s][i][k] * xs[s][i][k];
  for (uint s = 0; s < kStreams; ++s) {
    const float sum = simd_sum(sums[s]);
    if (lane == 0) scratch[sg * kStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kStreams + s];
    scale[s] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    const float sc = scale[s];
    for (uint i = 0; i < kChunks; ++i) {
      const uint c = s * kNormHidden + (i * kRowThreads + tid) * kVec;
      const FloatV ns = *reinterpret_cast<device const FloatV *>(norm + c);
      const FloatV v = xs[s][i] * sc * ns;
      *reinterpret_cast<device BFloatV *>(out + c) = BFloatV(v);
      if (p.inject) {
        for (uint j = 0; j < kStreams; ++j) {
          const FloatV wj = *reinterpret_cast<device const FloatV *>(inject + ulong(j) * width + c);
          for (uint k = 0; k < kVec; ++k) dots[j] += wj[k] * v[k];
        }
      }
    }
  }
  if (!p.inject) return;
  for (uint s = 0; s < kStreams; ++s) {
    const float sum = simd_sum(dots[s]);
    if (lane == 0) scratch[sg * kStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < kStreams) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g * kStreams + tid];
    weights[row * kStreams + tid] = 2.0f * splash_sigmoid(total / kStreams);
  }
}

// Decode's rows of an injecting mix: a threadgroup of
// HYPER_CONNECTION_NORM_QUARTER_THREADS threads per row, whose quarter q stands for the
// loaded row's threadgroup in stream q's sum and in injection weight q's dot:
// each of its threads sums its values of stream q, writes stream q's
// normalized values, then stages each stream's fp32 normalized values one
// stream at a time in threadgroup memory so all four quarters compute their
// injection dots without re-reading streams or norm from device memory.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_quarter_row(device float *streams, device const float *norm, device const float *inject,
                                   device bfloat *normalized, device float *weights, device const bfloat *branch,
                                   constant HyperConnectionParams &p, uint row, uint thread_id, uint lane,
                                   uint simdgroup, threadgroup float *scratch, threadgroup float *scales,
                                   threadgroup float *staged) {
#pragma clang fp reassociate(off)
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  static_assert(kNormValues % 2 == 0, "a thread's values per stream are even");
  constexpr uint kVec = (kNormValues % 4 == 0) ? 4 : 2;
  constexpr uint kChunks = kNormValues / kVec;
  using FloatV = vec<float, kVec>;
  using BFloatV = vec<bfloat, kVec>;
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  FloatV mine[kChunks];
  for (uint i = 0; i < kChunks; ++i)
    mine[i] = *reinterpret_cast<device const FloatV *>(x + q * kNormHidden + (i * kRowThreads + tid) * kVec);
  if (kCombines) {
    const float w = weights[row * kStreams + q];
    for (uint i = 0; i < kChunks; ++i) {
      const uint col = (i * kRowThreads + tid) * kVec;
      const uint c = q * kNormHidden + col;
      const FloatV b = FloatV(*reinterpret_cast<device const BFloatV *>(branch + ulong(row) * kNormHidden + col));
      for (uint k = 0; k < kVec; ++k) mine[i][k] = hyper_combined(mine[i][k], b[k], w);
      *reinterpret_cast<device FloatV *>(x + c) = mine[i];
    }
  }
  float sum = 0.0f;
  for (uint i = 0; i < kChunks; ++i)
    for (uint k = 0; k < kVec; ++k) sum += mine[i][k] * mine[i][k];
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  const float scale = scales[q];
  for (uint i = 0; i < kChunks; ++i) {
    const uint c = q * kNormHidden + (i * kRowThreads + tid) * kVec;
    const FloatV ns = *reinterpret_cast<device const FloatV *>(norm + c);
    mine[i] = mine[i] * scale * ns;
    *reinterpret_cast<device BFloatV *>(out + c) = BFloatV(mine[i]);
  }
  if (!p.inject) return;
  threadgroup FloatV *staged_v = reinterpret_cast<threadgroup FloatV *>(staged);
  device const float *w = inject + ulong(q) * width;
  float dot = 0.0f;
  for (uint s = 0; s < kStreams; ++s) {
    if (q == s) {
      for (uint i = 0; i < kChunks; ++i) staged_v[i * kRowThreads + tid] = mine[i];
    }
    FloatV ws[kChunks];
    for (uint i = 0; i < kChunks; ++i) {
      const uint c = s * kNormHidden + (i * kRowThreads + tid) * kVec;
      ws[i] = *reinterpret_cast<device const FloatV *>(w + c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < kChunks; ++i) {
      const FloatV sv = staged_v[i * kRowThreads + tid];
      for (uint k = 0; k < kVec; ++k) dot += ws[i][k] * sv[k];
    }
    if (s + 1 < kStreams) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  dot = simd_sum(dot);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

// 1-stream-per-TG no-inject norm: grid {rows, kStreams, 1}, 256 threads.
// Each TG processes one stream independently in exact hyper_norm_loaded_row order.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_noinj_stream_row(device float *streams, device const float *norm,
                                        device bfloat *normalized, device const float *weights,
                                        device const bfloat *branch, constant HyperConnectionParams &p,
                                        uint row, uint q, uint tid, uint lane, uint sg,
                                        threadgroup float *scratch) {
#pragma clang fp reassociate(off)
  constexpr uint kNormValues = kNormHidden / kRowThreads;
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  static_assert(kNormValues % 2 == 0, "a thread's values per stream are even");
  constexpr uint kVec = (kNormValues % 4 == 0) ? 4 : 2;
  constexpr uint kChunks = kNormValues / kVec;
  using FloatV = vec<float, kVec>;
  using BFloatV = vec<bfloat, kVec>;
  if (row >= p.rows || q >= kStreams) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width + q * kNormHidden;
  FloatV mine[kChunks];
  for (uint i = 0; i < kChunks; ++i)
    mine[i] = *reinterpret_cast<device const FloatV *>(x + (i * kRowThreads + tid) * kVec);
  if (kCombines) {
    const float w = weights[row * kStreams + q];
    for (uint i = 0; i < kChunks; ++i) {
      const uint col = (i * kRowThreads + tid) * kVec;
      const FloatV b = FloatV(*reinterpret_cast<device const BFloatV *>(branch + ulong(row) * kNormHidden + col));
      for (uint k = 0; k < kVec; ++k) mine[i][k] = hyper_combined(mine[i][k], b[k], w);
      *reinterpret_cast<device FloatV *>(x + col) = mine[i];
    }
  }
  float sum = 0.0f;
  for (uint i = 0; i < kChunks; ++i)
    for (uint k = 0; k < kVec; ++k) sum += mine[i][k] * mine[i][k];
  sum = simd_sum(sum);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[g];
    scratch[0] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = scratch[0];
  device bfloat *out = normalized + ulong(row) * width + q * kNormHidden;
  device const float *n = norm + q * kNormHidden;
  for (uint i = 0; i < kChunks; ++i) {
    const uint col = (i * kRowThreads + tid) * kVec;
    const FloatV ns = *reinterpret_cast<device const FloatV *>(n + col);
    *reinterpret_cast<device BFloatV *>(out + col) = BFloatV(mine[i] * scale * ns);
  }
}

// Bindings: the streams, the norm, the injection weights, the normalized
// rows, the mix's weights (combining, the mix before's until it writes its
// own) and the branch a combining pair adds (any buffer for the rest).
#define HYPER_NORM_ARGUMENTS                                                                                     \
  device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                  \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]]

#define HYPER_NORM_KERNEL_PAIR(name, hidden, combines)                                                          \
  kernel void name##_loaded_##hidden(                                                                             \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    hyper_norm_loaded_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row, tid,      \
                                            lane, sg, scratch);                                                   \
  }                                                                                                               \
  kernel void name##_quarters_##hidden(                                                                           \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {               \
    alignas(16) threadgroup float staged[hidden];                                                                 \
    threadgroup float scratch[kStreams * kSimdgroups];                                                            \
    threadgroup float scales[kStreams];                                                                           \
    hyper_norm_quarter_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row,          \
                                             thread_id, lane, simdgroup, scratch, scales, staged);                \
  }                                                                                                               \
  kernel void name##_noinj_streams_##hidden(                                                                      \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups];                                                                       \
    hyper_norm_noinj_stream_row<hidden, combines>(streams, norm, normalized, weights, branch, p, group.x,         \
                                                  group.y, tid, lane, sg, scratch);                               \
  }
#define HYPER_NORM_KERNELS(hidden)                                                                              \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_norm, hidden, false)                                                  \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_combine_norm, hidden, true)

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_KERNELS)

#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_KERNEL_PAIR
#undef HYPER_NORM_ARGUMENTS

// silu(low / streams) of the mix's low-rank projection, in place, where its
// down projection's tile did not apply it (gguf_epilogue's EpHyperLow).
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
kernel void hyper_connection_low_table16(device const bfloat *low [[buffer(0)]],
                                         device bfloat *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]],
                                         constant HyperConnectionParams &p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.rank, g, row, lane, bfloat(splash_silu(float(x[k]) / p.streams)),
                        bfloat(splash_silu(float(x[k + 1]) / p.streams)));
  }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  mixed[ulong(row) * p.hidden + d] = bfloat(sum / p.streams);
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void hyper_connection_mix_table16(device const bfloat *normalized [[buffer(0)]],
                                         device const bfloat *gate [[buffer(1)]],
                                         device bfloat *mixed [[buffer(2)]],
                                         device bfloat *table [[buffer(3)]],
                                         device float *sums [[buffer(4)]],
                                         constant HyperConnectionParams &p [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat values[kRowThreads];
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kRowThreads / 64) return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k],
                      values[k + 1]);
}

// Every stream plus the block's output scaled by the stream's injection weight.
kernel void hyper_connection_combine(device float *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = hyper_combined(x[s * p.hidden], b, weights[row * p.streams + s]);
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: Qwen3.8-Flash-Next's capture of a
// layer's output, which its DFlash2 draft reads (DFlashDraftLayout's
// target_hidden_reduction).
kernel void hyper_connection_stream_mean(device const float *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}
