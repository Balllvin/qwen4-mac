#include "metal/abi/KernelABI.h"
#include "metal/abi/NgramEmbedding.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/verify_tree.h"

#include <metal_stdlib>

using namespace metal;

// The n-gram embedding (metal/abi/NgramEmbedding.h), the Qwen4 architecture's
// PLE (model/Qwen4Exp.hpp), over a row's fp32 hyper-connected streams
// [rows][streams][hidden].

// The gate of a row: per stream the scaled dot product of the normalized
// key (the gathered n-gram rows' key projection) and the normalized stream,
// through a signed square root (of at least kNgramScoreFloor) and a sigmoid,
// gates the value projection. Writes the gated values (fp32, added to the
// streams) and their per-stream normalization (bf16), which the dilated
// convolution reads.
constant constexpr float kNgramScoreFloor = 1e-6f;
constant constexpr uint kNgramGateCached = 12;

// Vectorized per-(row, stream) gate when rows < 20 (fills all 20 GPU cores at B1/B2),
// or 1 TG per row when rows >= 20 (reuses v across streams without 4x redundant reads).
kernel void ngram_embedding_gate(device const bfloat *key [[buffer(0)]],
                                 device const bfloat *value [[buffer(1)]],
                                 device const float *streams [[buffer(2)]],
                                 device const float *key_norm [[buffer(3)]],
                                 device const float *query_norm [[buffer(4)]],
                                 device const float *convolution_norm [[buffer(5)]],
                                 device float *gated [[buffer(6)]],
                                 device bfloat *convolution_input [[buffer(7)]],
                                 constant NgramEmbeddingParams &p [[buffer(8)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = group.x;
  if (row >= p.rows) return;
  const uint width = p.streams * p.hidden;
  if (p.rows < 20) {
    threadgroup float scratch_kqv[kSimdgroups * 3];
    threadgroup float scratch_dot[kSimdgroups];
    const uint s = group.y;
    if (s >= p.streams) return;
    const uint stream_off = s * p.hidden;
    device const bfloat *k = key + ulong(row) * width + stream_off;
    device const float *x = streams + ulong(row) * width + stream_off;
    device const bfloat *v = value + ulong(row) * p.hidden;
    const bool vec4 = (p.hidden & 3u) == 0u;
    const bool cached_vec4 = vec4 && p.hidden <= (kNgramGateCached / 4u) * 4u * kRowThreads;
    if (cached_vec4) {
      constexpr uint kVecCached = kNgramGateCached / 4u;
      bfloat4 kv4[kVecCached], vv4[kVecCached];
      float4 qv4[kVecCached];
      float key_sum = 0.0f, query_sum = 0.0f, value_sum = 0.0f;
      uint idx = 0;
      for (uint d = tid * 4; d < p.hidden; d += kRowThreads * 4, ++idx) {
        const bfloat4 kb = *reinterpret_cast<device const bfloat4 *>(k + d);
        const bfloat4 vb = *reinterpret_cast<device const bfloat4 *>(v + d);
        const float4 qf = *reinterpret_cast<device const float4 *>(x + d);
        kv4[idx] = kb;
        vv4[idx] = vb;
        qv4[idx] = qf;
        const float4 kf = float4(kb), vf = float4(vb);
        key_sum += dot(kf, kf);
        query_sum += dot(qf, qf);
        value_sum += dot(vf, vf);
      }
      const float sg_k = simd_sum(key_sum);
      const float sg_q = simd_sum(query_sum);
      const float sg_v = simd_sum(value_sum);
      if (lane == 0) {
        scratch_kqv[sg * 3 + 0] = sg_k;
        scratch_kqv[sg * 3 + 1] = sg_q;
        scratch_kqv[sg * 3 + 2] = sg_v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float total_k = 0.0f, total_q = 0.0f, total_v = 0.0f;
      for (uint g = 0; g < kSimdgroups; ++g) {
        total_k += scratch_kqv[g * 3 + 0];
        total_q += scratch_kqv[g * 3 + 1];
        total_v += scratch_kqv[g * 3 + 2];
      }
      const float ks = rsqrt(total_k / p.hidden + kRmsEpsilon);
      const float qs = rsqrt(total_q / p.hidden + kRmsEpsilon);
      float dsum = 0.0f;
      idx = 0;
      for (uint d = tid * 4; d < p.hidden; d += kRowThreads * 4, ++idx) {
        const uint c = stream_off + d;
        const float4 kf = float4(kv4[idx]) * ks * *reinterpret_cast<device const float4 *>(key_norm + c);
        const float4 qf = qv4[idx] * qs * *reinterpret_cast<device const float4 *>(query_norm + c);
        dsum += dot(kf, qf);
      }
      const float sg_dot = simd_sum(dsum);
      if (lane == 0) scratch_dot[sg] = sg_dot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float total_dot = 0.0f;
      for (uint g = 0; g < kSimdgroups; ++g) total_dot += scratch_dot[g];
      const float score = total_dot / sqrt(float(p.hidden));
      const float gate = splash_sigmoid(sign(score) * sqrt(max(abs(score), kNgramScoreFloor)));
      const float cs = rsqrt(gate * gate * total_v / p.hidden + kRmsEpsilon);
      device float *g = gated + ulong(row) * width + stream_off;
      device bfloat *out = convolution_input + ulong(row) * width + stream_off;
      idx = 0;
      for (uint d = tid * 4; d < p.hidden; d += kRowThreads * 4, ++idx) {
        const uint c = stream_off + d;
        const float4 gv = float4(vv4[idx]) * gate;
        *reinterpret_cast<device float4 *>(g + d) = gv;
        *reinterpret_cast<device bfloat4 *>(out + d) =
            bfloat4(gv * cs * *reinterpret_cast<device const float4 *>(convolution_norm + c));
      }
      return;
    }
    const bool cached = p.hidden <= kNgramGateCached * kRowThreads;
    bfloat kv[kNgramGateCached], vv[kNgramGateCached];
    float qv[kNgramGateCached];
    float key_sum = 0.0f, query_sum = 0.0f, value_sum = 0.0f;
    uint idx = 0;
    for (uint d = tid; d < p.hidden; d += kRowThreads, ++idx) {
      const bfloat kb = k[d], vb = v[d];
      const float kf = float(kb), qf = x[d], vf = float(vb);
      if (cached) {
        kv[idx] = kb;
        qv[idx] = qf;
        vv[idx] = vb;
      }
      key_sum += kf * kf;
      query_sum += qf * qf;
      value_sum += vf * vf;
    }
    const float sg_k = simd_sum(key_sum);
    const float sg_q = simd_sum(query_sum);
    const float sg_v = simd_sum(value_sum);
    if (lane == 0) {
      scratch_kqv[sg * 3 + 0] = sg_k;
      scratch_kqv[sg * 3 + 1] = sg_q;
      scratch_kqv[sg * 3 + 2] = sg_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_k = 0.0f, total_q = 0.0f, total_v = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) {
      total_k += scratch_kqv[g * 3 + 0];
      total_q += scratch_kqv[g * 3 + 1];
      total_v += scratch_kqv[g * 3 + 2];
    }
    const float ks = rsqrt(total_k / p.hidden + kRmsEpsilon);
    const float qs = rsqrt(total_q / p.hidden + kRmsEpsilon);
    float dot = 0.0f;
    idx = 0;
    for (uint d = tid; d < p.hidden; d += kRowThreads, ++idx) {
      const uint c = stream_off + d;
      const float kf = cached ? float(kv[idx]) : float(k[d]);
      const float qf = cached ? qv[idx] : x[d];
      dot += (kf * ks * key_norm[c]) * (qf * qs * query_norm[c]);
    }
    const float sg_dot = simd_sum(dot);
    if (lane == 0) scratch_dot[sg] = sg_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_dot = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total_dot += scratch_dot[g];
    const float score = total_dot / sqrt(float(p.hidden));
    const float gate = splash_sigmoid(sign(score) * sqrt(max(abs(score), kNgramScoreFloor)));
    const float cs = rsqrt(gate * gate * total_v / p.hidden + kRmsEpsilon);
    device float *g = gated + ulong(row) * width + stream_off;
    device bfloat *out = convolution_input + ulong(row) * width + stream_off;
    idx = 0;
    for (uint d = tid; d < p.hidden; d += kRowThreads, ++idx) {
      const uint c = stream_off + d;
      const float gv = (cached ? float(vv[idx]) : float(v[d])) * gate;
      g[d] = gv;
      out[d] = bfloat(gv * cs * convolution_norm[c]);
    }
    return;
  }

  threadgroup float scratch_kqv[kSimdgroups * (2 * kStreams + 1)];
  threadgroup float scratch_dots[kSimdgroups * kStreams];
  device const bfloat *k = key + ulong(row) * width;
  device const float *x = streams + ulong(row) * width;
  device const bfloat *v = value + ulong(row) * p.hidden;
  float key_sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float query_sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float value_sum = 0.0f;
  const bool vec4 = (p.hidden & 3u) == 0u;
  if (vec4) {
    for (uint d = tid * 4; d < p.hidden; d += kRowThreads * 4) {
      const float4 vf = float4(*reinterpret_cast<device const bfloat4 *>(v + d));
      value_sum += dot(vf, vf);
      for (uint s = 0; s < p.streams; ++s) {
        const uint c = s * p.hidden + d;
        const float4 kf = float4(*reinterpret_cast<device const bfloat4 *>(k + c));
        const float4 qf = *reinterpret_cast<device const float4 *>(x + c);
        key_sums[s] += dot(kf, kf);
        query_sums[s] += dot(qf, qf);
      }
    }
  } else {
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const float vf = float(v[d]);
      value_sum += vf * vf;
      for (uint s = 0; s < p.streams; ++s) {
        const uint c = s * p.hidden + d;
        const float kv = float(k[c]), qv = x[c];
        key_sums[s] += kv * kv;
        query_sums[s] += qv * qv;
      }
    }
  }
  for (uint s = 0; s < p.streams; ++s) {
    const float sk = simd_sum(key_sums[s]);
    const float sq = simd_sum(query_sums[s]);
    if (lane == 0) {
      scratch_kqv[sg * (2 * kStreams + 1) + s] = sk;
      scratch_kqv[sg * (2 * kStreams + 1) + kStreams + s] = sq;
    }
  }
  const float sv = simd_sum(value_sum);
  if (lane == 0) scratch_kqv[sg * (2 * kStreams + 1) + 2 * kStreams] = sv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ks[kStreams], qs[kStreams];
  for (uint s = 0; s < p.streams; ++s) {
    float tk = 0.0f, tq = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) {
      tk += scratch_kqv[g * (2 * kStreams + 1) + s];
      tq += scratch_kqv[g * (2 * kStreams + 1) + kStreams + s];
    }
    ks[s] = rsqrt(tk / p.hidden + kRmsEpsilon);
    qs[s] = rsqrt(tq / p.hidden + kRmsEpsilon);
  }
  float total_v = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total_v += scratch_kqv[g * (2 * kStreams + 1) + 2 * kStreams];

  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (vec4) {
    for (uint s = 0; s < p.streams; ++s) {
      const float kss = ks[s], qss = qs[s];
      for (uint d = tid * 4; d < p.hidden; d += kRowThreads * 4) {
        const uint c = s * p.hidden + d;
        const float4 kf = float4(*reinterpret_cast<device const bfloat4 *>(k + c)) * kss *
                          *reinterpret_cast<device const float4 *>(key_norm + c);
        const float4 qf = *reinterpret_cast<device const float4 *>(x + c) * qss *
                          *reinterpret_cast<device const float4 *>(query_norm + c);
        dots[s] += dot(kf, qf);
      }
    }
  } else {
    for (uint s = 0; s < p.streams; ++s) {
      const float kss = ks[s], qss = qs[s];
      for (uint d = tid; d < p.hidden; d += kRowThreads) {
        const uint c = s * p.hidden + d;
        dots[s] += (float(k[c]) * kss * key_norm[c]) * (x[c] * qss * query_norm[c]);
      }
    }
  }
  for (uint s = 0; s < p.streams; ++s) {
    const float sd = simd_sum(dots[s]);
    if (lane == 0) scratch_dots[sg * kStreams + s] = sd;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gate[kStreams];
  for (uint s = 0; s < p.streams; ++s) {
    float td = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) td += scratch_dots[g * kStreams + s];
    const float score = td / sqrt(float(p.hidden));
    gate[s] = splash_sigmoid(sign(score) * sqrt(max(abs(score), kNgramScoreFloor)));
  }
  device float *g = gated + ulong(row) * width;
  device bfloat *out = convolution_input + ulong(row) * width;
  float cs[kStreams];
  for (uint s = 0; s < p.streams; ++s)
    cs[s] = rsqrt(gate[s] * gate[s] * total_v / p.hidden + kRmsEpsilon);
  if (vec4) {
    for (uint d = tid * 4; d < p.hidden; d += kRowThreads * 4) {
      const float4 vf = float4(*reinterpret_cast<device const bfloat4 *>(v + d));
      for (uint s = 0; s < p.streams; ++s) {
        const uint c = s * p.hidden + d;
        const float4 gv = vf * gate[s];
        *reinterpret_cast<device float4 *>(g + c) = gv;
        *reinterpret_cast<device bfloat4 *>(out + c) =
            bfloat4(gv * cs[s] * *reinterpret_cast<device const float4 *>(convolution_norm + c));
      }
    }
  } else {
    for (uint d = tid; d < p.hidden; d += kRowThreads) {
      const float vf = float(v[d]);
      for (uint s = 0; s < p.streams; ++s) {
        const uint c = s * p.hidden + d;
        const float gv = vf * gate[s];
        g[c] = gv;
        out[c] = bfloat(gv * cs[s] * convolution_norm[c]);
      }
    }
  }
}

// The depthwise convolution over each of a command's sequences' rows (a
// prompt chunk's sequences, or a verify step's lanes), threadgroup (row,
// channel group, sequence) of sequence s's rows its entry of the command's
// layout: tap k of channel c (taps[c][k]) reads the input (taps - 1 - k) *
// dilation rows back, before the sequence's first row from its history
// (history_in s); silu of the sum and the gated values are added to the
// streams. With write_history, the sequence's history after its rows
// (history_out s). A verify block's rows (p.tree, a row's place in `tree`)
// count back along their paths; a prompt's bind another buffer for the
// tree, which they do not read. A row past its sequence's rows and history,
// or a sequence whose rows run past the command's, writes nothing.
kernel void ngram_embedding_conv(device const bfloat *input [[buffer(0)]],
                                 device const float *taps [[buffer(1)]],
                                 device const float *gated [[buffer(2)]],
                                 device float *streams [[buffer(3)]],
                                 device const SplashLaneRows *layout [[buffer(4)]],
                                 device const SplashTreeRow *tree [[buffer(5)]],
                                 constant NgramEmbeddingParams &p [[buffer(6)]],
                                 constant ulong *history_tables [[buffer(7)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint width = p.streams * p.hidden;
  const uint c = (group.y * NGRAM_EMBEDDING_CONV_THREADS + tid) * 4;
  const uint row = group.x, s = group.z;
  if (c >= width || s >= min(p.sequences, SPLASH_MAXIMUM_BATCH_WIDTH)) return;
  const SplashLaneRows rows = layout[s];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  device const bfloat *sequence = input + ulong(rows.first) * width;
  device const bfloat *history_in = lane_address<const bfloat>(history_tables, s);
  const int history = int((p.taps - 1) * p.dilation);
  if (c + 3 < width && (width & 3u) == 0u) {
    const auto at4 = [&](int t) -> float4 {
      device const bfloat *src = t >= 0 ? sequence + ulong(t) * width + c
                                        : history_in + ulong(history + t) * width + c;
      return float4(*reinterpret_cast<device const bfloat4 *>(src));
    };
    if (row < rows.rows) {
      const uint packed = rows.first + row;
      const uint path = p.tree ? tree[packed].ancestors : 0u;
      const int depth = p.tree ? int(tree[packed].depth) : int(row);
      float4 sum = 0.0f;
      if (p.taps == 4) {
        const float4 w0 = *reinterpret_cast<device const float4 *>(taps + ulong(c + 0) * 4);
        const float4 w1 = *reinterpret_cast<device const float4 *>(taps + ulong(c + 1) * 4);
        const float4 w2 = *reinterpret_cast<device const float4 *>(taps + ulong(c + 2) * 4);
        const float4 w3 = *reinterpret_cast<device const float4 *>(taps + ulong(c + 3) * 4);
        const float4 wt[4] = {
            float4(w0.x, w1.x, w2.x, w3.x),
            float4(w0.y, w1.y, w2.y, w3.y),
            float4(w0.z, w1.z, w2.z, w3.z),
            float4(w0.w, w1.w, w2.w, w3.w),
        };
        for (uint k = 0; k < 4; ++k) {
          const int back = depth - int((3 - k) * p.dilation);
          sum += wt[k] * at4(back >= 0 && p.tree ? int(splash_path_row(path, uint(back))) : back);
        }
      } else {
        for (uint k = 0; k < p.taps; ++k) {
          const int back = depth - int((p.taps - 1 - k) * p.dilation);
          const float4 w(taps[ulong(c + 0) * p.taps + k], taps[ulong(c + 1) * p.taps + k],
                         taps[ulong(c + 2) * p.taps + k], taps[ulong(c + 3) * p.taps + k]);
          sum += w * at4(back >= 0 && p.tree ? int(splash_path_row(path, uint(back))) : back);
        }
      }
      const ulong i = ulong(packed) * width + c;
      const float4 g4 = *reinterpret_cast<device const float4 *>(gated + i);
      const float4 silu4(splash_silu(sum.x), splash_silu(sum.y), splash_silu(sum.z), splash_silu(sum.w));
      *reinterpret_cast<device float4 *>(streams + i) += g4 + silu4;
    } else if (p.write_history && row - rows.rows < uint(history)) {
      const int j = int(row - rows.rows);
      const int src_t = int(rows.rows) - history + j;
      device bfloat *history_out = lane_address<bfloat>(history_tables, p.sequences + s);
      device const bfloat *src = src_t >= 0 ? sequence + ulong(src_t) * width + c
                                            : history_in + ulong(history + src_t) * width + c;
      *reinterpret_cast<device bfloat4 *>(history_out + ulong(j) * width + c) =
          *reinterpret_cast<device const bfloat4 *>(src);
    }
    return;
  }
  const auto at = [&](int t, uint ch) -> float {
    return t >= 0 ? float(sequence[ulong(t) * width + ch]) : float(history_in[ulong(history + t) * width + ch]);
  };
  for (uint ch = c; ch < min(c + 4, width); ++ch) {
    if (row < rows.rows) {
      const uint packed = rows.first + row;
      const uint path = p.tree ? tree[packed].ancestors : 0u;
      const int depth = p.tree ? int(tree[packed].depth) : int(row);
      float sum = 0.0f;
      for (uint k = 0; k < p.taps; ++k) {
        const int back = depth - int((p.taps - 1 - k) * p.dilation);
        sum += taps[ulong(ch) * p.taps + k] *
               at(back >= 0 && p.tree ? int(splash_path_row(path, uint(back))) : back, ch);
      }
      const ulong i = ulong(packed) * width + ch;
      streams[i] += gated[i] + splash_silu(sum);
    } else if (p.write_history && row - rows.rows < uint(history)) {
      const int j = int(row - rows.rows);
      device bfloat *history_out = lane_address<bfloat>(history_tables, p.sequences + s);
      history_out[ulong(j) * width + ch] = bfloat(at(int(rows.rows) - history + j, ch));
    }
  }
}

// The history after a sequence's first `rows` rows, or the rows of a
// verify block's `path` (a row mask, its `rows` rows in order): its history
// before, then the convolution inputs; threadgroup (j, y) writes row j's
// channels from y x kRowThreads on.
inline void ngram_history_rows(device const bfloat *input, device const bfloat *history_in,
                               device bfloat *history_out, constant NgramEmbeddingParams &p, uint rows,
                               uint path, uint2 group, uint tid) {
  const uint width = p.streams * p.hidden;
  const uint history = (p.taps - 1) * p.dilation;
  const uint c = group.y * kRowThreads + tid, j = group.x;
  if (c >= width || j >= history) return;
  const int source = int(rows) - int(history) + int(j);
  if (source < 0) {
    history_out[ulong(j) * width + c] = history_in[ulong(int(history) + source) * width + c];
    return;
  }
  const uint row = path ? splash_path_row(path, uint(source)) : uint(source);
  history_out[ulong(j) * width + c] = input[ulong(row) * width + c];
}

// The history after a prefill sequence's first p.rows rows (a state captured
// inside its command).
kernel void ngram_embedding_history(device const bfloat *input [[buffer(0)]],
                                    device const bfloat *history_in [[buffer(1)]],
                                    device bfloat *history_out [[buffer(2)]],
                                    constant NgramEmbeddingParams &p [[buffer(3)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  ngram_history_rows(input, history_in, history_out, p, p.rows, 0, group, tid);
}

// The history after each lane's accepted path of its verify block, a row
// mask the GPU wrote (acceptance's retained rows, paths[l]) of the lane's
// rows its entry of the step's layout holds: threadgroup (j, y, lane), from
// the lane's history before (history_in l) to its history after
// (history_out l). A fold (p.fold_rows) takes the path's first p.fold_rows
// rows alone, the history the commit writes where the lane retained exactly
// those, and a path of fewer leaves its history_out as it was. A lane whose
// rows run past the step's writes nothing.
inline void ngram_history_all_rows(device const bfloat *input, device const bfloat *history_in,
                                   device bfloat *history_out, constant NgramEmbeddingParams &p, uint rows,
                                   uint path, uint y_group, uint tid) {
  const uint width = p.streams * p.hidden;
  const uint history = (p.taps - 1) * p.dilation;
  const uint c = (y_group * kRowThreads + tid) * 4;
  if (c >= width) return;
  if (c + 3 < width && (width & 3u) == 0u) {
    for (uint j = 0; j < history; ++j) {
      const int source = int(rows) - int(history) + int(j);
      device const bfloat *src =
          source < 0 ? history_in + ulong(int(history) + source) * width + c
                     : input + ulong(path ? splash_path_row(path, uint(source)) : uint(source)) * width + c;
      *reinterpret_cast<device bfloat4 *>(history_out + ulong(j) * width + c) =
          *reinterpret_cast<device const bfloat4 *>(src);
    }
    return;
  }
  for (uint ch = c; ch < min(c + 4, width); ++ch) {
    for (uint j = 0; j < history; ++j) {
      const int source = int(rows) - int(history) + int(j);
      if (source < 0) {
        history_out[ulong(j) * width + ch] = history_in[ulong(int(history) + source) * width + ch];
      } else {
        const uint row = path ? splash_path_row(path, uint(source)) : uint(source);
        history_out[ulong(j) * width + ch] = input[ulong(row) * width + ch];
      }
    }
  }
}

kernel void ngram_embedding_commit(device const bfloat *input [[buffer(0)]],
                                   device const uint *paths [[buffer(1)]],
                                   device const SplashLaneRows *layout [[buffer(2)]],
                                   constant NgramEmbeddingParams &p [[buffer(3)]],
                                   constant ulong *history_tables [[buffer(4)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  const uint lane = group.z;
  if (lane >= min(p.sequences, SPLASH_MAXIMUM_BATCH_WIDTH)) return;
  const SplashLaneRows rows = layout[lane];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const uint path = paths[lane], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained) return;
  ngram_history_all_rows(input + ulong(rows.first) * p.streams * p.hidden,
                         lane_address<const bfloat>(history_tables, lane),
                         lane_address<bfloat>(history_tables, p.sequences + lane), p,
                         taken, path, group.y, tid);
}

// The table rows of each lane's rows of a verify step (model/Qwen4Steps.cpp
// qwen4PleRows on the CPU): heads of the 2- to ngram-gram hashes of the row's
// token and those before it on its path, cut at EOS or the sequence's start.
// A thread per row of the step (of whole threadgroups, whose threads past the
// step's rows write nothing): its lane is the last whose first row is at most
// it. A row of no lane, past that lane's rows (VerifyRowsParams), takes
// the table rows of lane 0's anchor, whose token it carries: rows of the
// table, which the step's PLE gathers by them, and the same rows, which a
// streamed table stages once.
kernel void ngram_embedding_hash(device const uint *tokens [[buffer(0)]],
                                 device const SplashTreeRow *tree [[buffer(1)]],
                                 device const SplashLaneRows *lane_rows [[buffer(2)]],
                                 device const uint *before [[buffer(3)]],
                                 device uint *indices [[buffer(4)]],
                                 constant NgramHashParams &p [[buffer(5)]],
                                 uint index [[threadgroup_position_in_grid]],
                                 uint sg_lane [[thread_index_in_simdgroup]]) {
  static_assert(NGRAM_EMBEDDING_MAXIMUM_HEADS <= 32, "every head fits in one simdgroup");
  if (index >= p.rows) return;
  uint ctx[NGRAM_EMBEDDING_MAXIMUM_NGRAM];
  if (sg_lane == 0) {
    uint lane = 0;
    for (uint l = 1; l < min(p.lanes, uint(SPLASH_MAXIMUM_BATCH_WIDTH)); ++l)
      lane = index >= lane_rows[l].first ? l : lane;
    uint at = index;
    if (index - lane_rows[lane].first >= lane_rows[lane].rows) {
      lane = 0;
      at = lane_rows[0].first;
    }
    const uint first = lane_rows[lane].first;
    ctx[0] = tokens[at];
    bool cut = false;
    uint row = at - first;
    const uint depth = tree[at].depth;
    for (uint back = 1; back < p.ngram; ++back) {
      uint previous;
      if (back <= depth) {
        row = tree[first + row].parent;
        previous = tokens[first + row];
      } else {
        previous = before[lane * (p.ngram - 1) + (back - depth - 1)];
      }
      cut = cut || previous == NGRAM_EMBEDDING_NONE || previous == p.eos;
      ctx[back] = cut ? p.eos : previous;
    }
  }
  for (uint back = 0; back < p.ngram; ++back) ctx[back] = simd_broadcast(ctx[back], 0);
  const uint heads = (p.ngram - 1) * p.heads_per_ngram;
  if (sg_lane < heads) {
    const uint gram = 2 + sg_lane / p.heads_per_ngram;
    ulong mixed = ulong(ctx[0]) * p.multipliers[0];
    for (uint j = 1; j < gram; ++j) mixed ^= ulong(ctx[j]) * p.multipliers[j];
    indices[ulong(index) * heads + sg_lane] = uint(mixed % p.vocabularies[sg_lane] + p.offsets[sg_lane]);
  }
}
