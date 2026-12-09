#include "metal/abi/Lora.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kSmallThreads = 128;
constant constexpr uint kSmallSimdgroups = kSmallThreads / 32;
constant constexpr uint kSmallRows = 8;
constant constexpr uint kTileThreads = 128;
constant constexpr uint kTileBK = 32;
constant constexpr uint kTileKStride = 36;

template <typename T>
inline bool is_aligned2(device const T *p) {
  return (ulong(p) & (2ul * sizeof(T) - 1ul)) == 0ul;
}

inline bool is_aligned2_rw(device bfloat *p) {
  return (ulong(p) & 3ul) == 0ul;
}

inline float2 load_f2(device const bfloat *p) {
  return float2(*reinterpret_cast<device const bfloat2 *>(p));
}
inline float2 load_f2(device const half *p) {
  return float2(*reinterpret_cast<device const half2 *>(p));
}
inline float2 load_f2(device const float *p) {
  return *reinterpret_cast<device const float2 *>(p);
}

inline void add_scaled_bfloat2(device bfloat *dst, float2 delta) {
  device bfloat2 *p = reinterpret_cast<device bfloat2 *>(dst);
  *p = bfloat2(float2(*p) + delta);
}

template <typename T>
inline bool is_aligned4(device const T *p) {
  return (ulong(p) & (4ul * sizeof(T) - 1ul)) == 0ul;
}

inline bool is_aligned4_rw(device bfloat *p) {
  return (ulong(p) & 7ul) == 0ul;
}

inline float4 load_f4(device const bfloat *p) {
  return float4(*reinterpret_cast<device const bfloat4 *>(p));
}
inline float4 load_f4(device const half *p) {
  return float4(*reinterpret_cast<device const half4 *>(p));
}
inline float4 load_f4(device const float *p) {
  return *reinterpret_cast<device const float4 *>(p);
}

inline void add_scaled_bfloat4(device bfloat *dst, float4 delta) {
  device bfloat4 *p = reinterpret_cast<device bfloat4 *>(dst);
  *p = bfloat4(float4(*p) + delta);
}

// Resolves global rank `gr` in [0, p.total_rank) to its adapter slice and
// local rank row pointer in `a0/a1/a2`.
template <typename WeightT>
inline device const WeightT *batch_a_row(constant LoraBatchParams &p,
                                         device const WeightT *a0,
                                         device const WeightT *a1,
                                         device const WeightT *a2,
                                         uint gr) {
  if (gr < p.slices[0].rank) {
    return a0 + ulong(gr) * p.input_width;
  }
  if (p.count > 1 && gr < p.slices[1].rank_offset + p.slices[1].rank) {
    return a1 + ulong(gr - p.slices[1].rank_offset) * p.input_width;
  }
  return a2 + ulong(gr - p.slices[2].rank_offset) * p.input_width;
}

// ---------------------------------------------------------------------------
// Small-row register-tiled Project A (up to 8 rows per TG, 2 ranks per TG)
// ---------------------------------------------------------------------------
template <typename WeightT>
inline void lora_project_a_small_core(device const bfloat *input,
                                      device const WeightT *a_row0,
                                      device const WeightT *a_row1,
                                      device float *hidden,
                                      uint rows,
                                      uint input_width,
                                      uint input_stride,
                                      uint total_rank,
                                      uint2 group,
                                      uint tid,
                                      uint lane,
                                      uint sg,
                                      threadgroup float (&partials)[kSmallSimdgroups][kSmallRows][2]) {
  const uint r0 = group.x * 2u;
  const uint row0 = group.y * kSmallRows;
  if (row0 >= rows || r0 >= total_rank) return;
  const uint row_count = min(kSmallRows, rows - row0);

  device const bfloat *x_base = input + ulong(row0) * input_stride;
  float s0[kSmallRows];
  float s1[kSmallRows];
  #pragma unroll
  for (uint m = 0; m < kSmallRows; ++m) {
    s0[m] = 0.0f;
    s1[m] = 0.0f;
  }

  const bool vec_ok = (input_width >= 4u) &&
                      ((ulong(x_base) & 7ul) == 0ul) &&
                      ((input_stride & 3u) == 0u) &&
                      is_aligned4(a_row0) &&
                      is_aligned4(a_row1);

  if (vec_ok) {
    const uint k_vec_end = input_width & ~3u;
    if (row_count == 1u) {
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (uint k = tid * 4u; k < k_vec_end; k += kSmallThreads * 4u) {
        const float4 xv = load_f4(x_base + k);
        acc0 += dot(xv, load_f4(a_row0 + k));
        acc1 += dot(xv, load_f4(a_row1 + k));
      }
      s0[0] = acc0;
      s1[0] = acc1;
    } else {
      for (uint k = tid * 4u; k < k_vec_end; k += kSmallThreads * 4u) {
        const float4 av0 = load_f4(a_row0 + k);
        const float4 av1 = load_f4(a_row1 + k);
        #pragma unroll
        for (uint m = 0; m < kSmallRows; ++m) {
          if (m < row_count) {
            const float4 xv = load_f4(x_base + ulong(m) * input_stride + k);
            s0[m] += dot(xv, av0);
            s1[m] += dot(xv, av1);
          }
        }
      }
    }
    const uint k_tail = k_vec_end + tid;
    if (k_tail < input_width) {
      const float a0s = float(a_row0[k_tail]);
      const float a1s = float(a_row1[k_tail]);
      #pragma unroll
      for (uint m = 0; m < kSmallRows; ++m) {
        if (m < row_count) {
          const float xs = float(x_base[ulong(m) * input_stride + k_tail]);
          s0[m] += xs * a0s;
          s1[m] += xs * a1s;
        }
      }
    }
  } else {
    for (uint k = tid; k < input_width; k += kSmallThreads) {
      const float a0s = float(a_row0[k]);
      const float a1s = float(a_row1[k]);
      #pragma unroll
      for (uint m = 0; m < kSmallRows; ++m) {
        if (m < row_count) {
          const float xs = float(x_base[ulong(m) * input_stride + k]);
          s0[m] += xs * a0s;
          s1[m] += xs * a1s;
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < kSmallRows; ++m) {
    if (m < row_count) {
      const float v0 = simd_sum(s0[m]);
      const float v1 = simd_sum(s1[m]);
      if (lane == 0u) {
        partials[sg][m][0] = v0;
        partials[sg][m][1] = v1;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < row_count * 2u) {
    const uint m = tid >> 1;
    const uint j = tid & 1u;
    const uint r = r0 + j;
    if (r < total_rank) {
      const float total = partials[0][m][j] + partials[1][m][j] +
                          partials[2][m][j] + partials[3][m][j];
      hidden[ulong(row0 + m) * total_rank + r] = total;
    }
  }
}

template <typename WeightT>
inline void lora_project_a_small_impl(device const bfloat *input,
                                      device const WeightT *a,
                                      device float *hidden,
                                      constant LoraParams &p,
                                      uint2 group,
                                      uint tid,
                                      uint lane,
                                      uint sg,
                                      threadgroup float (&partials)[kSmallSimdgroups][kSmallRows][2]) {
  const uint r0 = group.x * 2u;
  if (r0 >= p.rank) return;
  const uint r1 = min(r0 + 1u, p.rank - 1u);
  lora_project_a_small_core(input,
                            a + ulong(r0) * p.input_width,
                            a + ulong(r1) * p.input_width,
                            hidden,
                            p.rows,
                            p.input_width,
                            p.input_stride,
                            p.rank,
                            group, tid, lane, sg, partials);
}

template <typename WeightT>
inline void lora_project_a_batch_small_impl(device const bfloat *input,
                                            device const WeightT *a0,
                                            device const WeightT *a1,
                                            device const WeightT *a2,
                                            device float *hidden,
                                            constant LoraBatchParams &p,
                                            uint2 group,
                                            uint tid,
                                            uint lane,
                                            uint sg,
                                            threadgroup float (&partials)[kSmallSimdgroups][kSmallRows][2]) {
  const uint r0 = group.x * 2u;
  if (r0 >= p.total_rank) return;
  const uint r1 = min(r0 + 1u, p.total_rank - 1u);
  lora_project_a_small_core(input,
                            batch_a_row(p, a0, a1, a2, r0),
                            batch_a_row(p, a0, a1, a2, r1),
                            hidden,
                            p.rows,
                            p.input_width,
                            p.input_stride,
                            p.total_rank,
                            group, tid, lane, sg, partials);
}

// ---------------------------------------------------------------------------
// Batched Tiled simdgroup_matrix Project A (TM x TN, BK=32, 4 simdgroups)
// ---------------------------------------------------------------------------
template <uint TM, uint TN>
union alignas(16) LoraProjAStage {
  struct {
    float x[TM * kTileKStride];
    float a[kTileBK * (TN + 4u)];
  } k;
  float out[TM * TN];
};

template <typename WeightT, uint TM, uint TN, bool IsBatch>
inline void lora_project_a_tiled_impl(device const bfloat *input,
                                      device const WeightT *a0,
                                      device const WeightT *a1,
                                      device const WeightT *a2,
                                      device float *hidden,
                                      uint rows,
                                      uint input_width,
                                      uint input_stride,
                                      uint total_rank,
                                      constant LoraBatchParams *bp,
                                      uint2 group,
                                      uint tid,
                                      uint lane,
                                      uint sg,
                                      threadgroup LoraProjAStage<TM, TN> &stage) {
  constexpr uint TN_STRIDE = TN + 4u;
  constexpr uint M_SUB = TM / 2u;
  constexpr uint N_SUB = TN / 2u;
  constexpr uint M_FRAGS = M_SUB / 8u;
  constexpr uint N_FRAGS = N_SUB / 8u;
  constexpr uint X_VECS = (TM * kTileBK) / (kTileThreads * 4u);
  constexpr uint A_VECS = (TN * kTileBK) / (kTileThreads * 4u);

  const uint row0 = group.y * TM;
  const uint r0 = group.x * TN;
  if (row0 >= rows || r0 >= total_rank) return;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);

  float2 acc[M_FRAGS][N_FRAGS];
  #pragma unroll
  for (uint m = 0; m < M_FRAGS; ++m)
    #pragma unroll
    for (uint n = 0; n < N_FRAGS; ++n)
      acc[m][n] = float2(0.0f);

  const bool full_m = (row0 + TM <= rows);
  const bool full_n = (r0 + TN <= total_rank);
  const bool x_aligned = ((ulong(input + ulong(row0) * input_stride) & 7ul) == 0ul) &&
                         ((input_stride & 3u) == 0u);

  // Pre-resolve A row pointers for the fast path so the K-loop has zero slice lookup.
  device const WeightT *a_rows[A_VECS];
  bool a_aligned = full_n;
  #pragma unroll
  for (uint s = 0; s < A_VECS; ++s) {
    const uint v = tid + s * kTileThreads;
    const uint c = v >> 3;
    const uint gr = min(r0 + c, total_rank - 1u);
    device const WeightT *ptr = IsBatch
        ? batch_a_row(*bp, a0, a1, a2, gr)
        : (a0 + ulong(gr) * input_width);
    a_rows[s] = ptr;
    if (!is_aligned4(ptr)) a_aligned = false;
  }

  for (uint k0 = 0; k0 < input_width; k0 += kTileBK) {
    const bool full_k = (k0 + kTileBK <= input_width);

    if (full_k && full_m && x_aligned) {
      #pragma unroll
      for (uint s = 0; s < X_VECS; ++s) {
        const uint v = tid + s * kTileThreads;
        const uint m = v >> 3;
        const uint kk = (v & 7u) << 2;
        const float4 xv = load_f4(input + ulong(row0 + m) * input_stride + k0 + kk);
        *reinterpret_cast<threadgroup float4 *>(stage.k.x + m * kTileKStride + kk) = xv;
      }
    } else {
      for (uint idx = tid; idx < TM * kTileBK; idx += kTileThreads) {
        const uint m = idx / kTileBK;
        const uint kk = idx % kTileBK;
        stage.k.x[m * kTileKStride + kk] =
            (row0 + m < rows && k0 + kk < input_width)
                ? float(input[ulong(row0 + m) * input_stride + k0 + kk])
                : 0.0f;
      }
    }

    if (full_k && full_n && a_aligned) {
      #pragma unroll
      for (uint s = 0; s < A_VECS; ++s) {
        const uint v = tid + s * kTileThreads;
        const uint c = v >> 3;
        const uint kk = (v & 7u) << 2;
        const float4 av = load_f4(a_rows[s] + k0 + kk);
        stage.k.a[(kk + 0u) * TN_STRIDE + c] = av.x;
        stage.k.a[(kk + 1u) * TN_STRIDE + c] = av.y;
        stage.k.a[(kk + 2u) * TN_STRIDE + c] = av.z;
        stage.k.a[(kk + 3u) * TN_STRIDE + c] = av.w;
      }
    } else {
      for (uint idx = tid; idx < TN * kTileBK; idx += kTileThreads) {
        const uint c = idx / kTileBK;
        const uint kk = idx % kTileBK;
        float val = 0.0f;
        if (r0 + c < total_rank && k0 + kk < input_width) {
          device const WeightT *ptr = IsBatch
              ? batch_a_row(*bp, a0, a1, a2, r0 + c)
              : (a0 + ulong(r0 + c) * input_width);
          val = float(ptr[k0 + kk]);
        }
        stage.k.a[kk * TN_STRIDE + c] = val;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < kTileBK; kk += 8u) {
      float2 ax[M_FRAGS];
      float2 ba[N_FRAGS];
      #pragma unroll
      for (uint m = 0; m < M_FRAGS; ++m) {
        ax[m] = *reinterpret_cast<threadgroup const float2 *>(
            stage.k.x + (sg_m * M_SUB + m * 8u + l.fm) * kTileKStride + kk + l.fn);
      }
      #pragma unroll
      for (uint n = 0; n < N_FRAGS; ++n) {
        ba[n] = *reinterpret_cast<threadgroup const float2 *>(
            stage.k.a + (kk + l.fm) * TN_STRIDE + sg_n * N_SUB + n * 8u + l.fn);
      }
      #pragma unroll
      for (uint m = 0; m < M_FRAGS; ++m) {
        #pragma unroll
        for (uint n = 0; n < N_FRAGS; ++n) {
          sgmatrix::mma_acc<float>(acc[m][n], ax[m], ba[n]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint m = 0; m < M_FRAGS; ++m) {
    #pragma unroll
    for (uint n = 0; n < N_FRAGS; ++n) {
      *reinterpret_cast<threadgroup float2 *>(
          stage.out + (sg_m * M_SUB + m * 8u + l.fm) * TN + sg_n * N_SUB + n * 8u + l.fn) = acc[m][n];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < TM * TN; idx += kTileThreads) {
    const uint m = idx / TN;
    const uint c = idx % TN;
    if (row0 + m < rows && r0 + c < total_rank) {
      hidden[ulong(row0 + m) * total_rank + r0 + c] = stage.out[idx];
    }
  }
}

// ---------------------------------------------------------------------------
// Small-row Add B: non-transposed B [output_width, rank]
// 128 threads = 32 columns * 4 threads/col (coalesced along R) -> bfloat4 RMW
// ---------------------------------------------------------------------------
constant constexpr uint kSmallAddBN = 32;

template <typename WeightT>
inline void lora_add_b_small_core(device const float *hidden,
                                  device const WeightT *b,
                                  device bfloat *output,
                                  uint rows,
                                  uint output_width,
                                  uint rank,
                                  uint hidden_stride,
                                  uint hidden_offset,
                                  uint output_stride,
                                  uint output_offset,
                                  float scale,
                                  uint col0,
                                  uint row0,
                                  uint tid,
                                  threadgroup float (&tg_h)[kSmallRows][LORA_MAXIMUM_RANK],
                                  threadgroup float (&tg_out)[kSmallRows][kSmallAddBN]) {
  if (row0 >= rows || col0 >= output_width) return;
  const uint row_count = min(kSmallRows, rows - row0);

  for (uint idx = tid; idx < row_count * rank; idx += kTileThreads) {
    const uint m = idx / rank;
    const uint r = idx % rank;
    tg_h[m][r] = hidden[ulong(row0 + m) * hidden_stride + hidden_offset + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_local = tid >> 2;
  const uint r_lane = tid & 3u;
  const uint col = col0 + col_local;

  float acc[kSmallRows];
  #pragma unroll
  for (uint m = 0; m < kSmallRows; ++m) acc[m] = 0.0f;

  if (col < output_width) {
    device const WeightT *b_row = b + ulong(col) * rank;
    if (rank >= 16u && is_aligned4(b_row)) {
      const uint r_vec_end = rank & ~15u;
      for (uint r = r_lane * 4u; r < r_vec_end; r += 16u) {
        const float4 bv = load_f4(b_row + r);
        #pragma unroll
        for (uint m = 0; m < kSmallRows; ++m) {
          if (m < row_count) {
            const float4 hv = float4(tg_h[m][r], tg_h[m][r + 1u], tg_h[m][r + 2u], tg_h[m][r + 3u]);
            acc[m] += dot(hv, bv);
          }
        }
      }
      for (uint r = r_vec_end + r_lane; r < rank; r += 4u) {
        const float bval = float(b_row[r]);
        #pragma unroll
        for (uint m = 0; m < kSmallRows; ++m) {
          if (m < row_count) acc[m] += tg_h[m][r] * bval;
        }
      }
    } else {
      for (uint r = r_lane; r < rank; r += 4u) {
        const float bval = float(b_row[r]);
        #pragma unroll
        for (uint m = 0; m < kSmallRows; ++m) {
          if (m < row_count) acc[m] += tg_h[m][r] * bval;
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < kSmallRows; ++m) {
    if (m < row_count) {
      float v = acc[m];
      v += simd_shuffle_xor(v, 1);
      v += simd_shuffle_xor(v, 2);
      if (r_lane == 0u) tg_out[m][col_local] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 8 quads per row -> 32 threads update 4 rows/step with bfloat4 RMW.
  constexpr uint vecs_per_row = kSmallAddBN / 4u;
  for (uint v = tid; v < row_count * vecs_per_row; v += kTileThreads) {
    const uint m = v / vecs_per_row;
    const uint c4 = (v % vecs_per_row) * 4u;
    const uint out_col = col0 + c4;
    if (out_col >= output_width) continue;
    device bfloat *out_ptr = output + ulong(row0 + m) * output_stride + output_offset + out_col;
    const float4 d = (*reinterpret_cast<threadgroup const float4 *>(tg_out[m] + c4)) * scale;
    if (out_col + 3u < output_width && is_aligned4_rw(out_ptr)) {
      add_scaled_bfloat4(out_ptr, d);
    } else {
      for (uint i = 0; i < 4u && out_col + i < output_width; ++i) {
        out_ptr[i] = bfloat(float(out_ptr[i]) + d[i]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Small-row Add B Transposed: B [rank, output_width]
// 128 threads (4 simdgroups) split `rank` across 32 contiguous columns per TG:
// 100% coalesced 64B/128B reads of B, B loaded ONCE per 8-row tile.
// ---------------------------------------------------------------------------
constant constexpr uint kSmallAddBTThreads = 128;
constant constexpr uint kSmallAddBTN = 32;

template <typename WeightT>
inline void lora_add_b_t_small_core(device const float *hidden,
                                    device const WeightT *b,
                                    device bfloat *output,
                                    uint rows,
                                    uint output_width,
                                    uint rank,
                                    uint hidden_stride,
                                    uint hidden_offset,
                                    uint output_stride,
                                    uint output_offset,
                                    float scale,
                                    uint col0,
                                    uint row0,
                                    uint tid,
                                    uint lane,
                                    uint sg,
                                    threadgroup float (&tg_h)[kSmallRows][LORA_MAXIMUM_RANK],
                                    threadgroup float (&tg_red)[4][kSmallRows][kSmallAddBTN]) {
  if (row0 >= rows || col0 >= output_width) return;
  const uint row_count = min(kSmallRows, rows - row0);

  for (uint idx = tid; idx < row_count * rank; idx += kSmallAddBTThreads) {
    const uint m = idx / rank;
    const uint r = idx % rank;
    tg_h[m][r] = hidden[ulong(row0 + m) * hidden_stride + hidden_offset + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col = col0 + lane;
  const bool col_valid = (col < output_width);

  if (row_count == 1u) {
    float acc0 = 0.0f;
    if (col_valid) {
      for (uint r = sg; r < rank; r += 4u) {
        acc0 += tg_h[0][r] * float(b[ulong(r) * output_width + col]);
      }
    }
    tg_red[sg][0][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kSmallAddBTN && col0 + tid < output_width) {
      const float tot = (tg_red[0][0][tid] + tg_red[1][0][tid] +
                         tg_red[2][0][tid] + tg_red[3][0][tid]) * scale;
      device bfloat *out_ptr = output + ulong(row0) * output_stride + output_offset + col0 + tid;
      *out_ptr = bfloat(float(*out_ptr) + tot);
    }
    return;
  }

  float acc[kSmallRows];
  #pragma unroll
  for (uint m = 0; m < kSmallRows; ++m) acc[m] = 0.0f;

  if (col_valid) {
    for (uint r = sg; r < rank; r += 4u) {
      const float bv = float(b[ulong(r) * output_width + col]);
      #pragma unroll
      for (uint m = 0; m < kSmallRows; ++m) {
        if (m < row_count) acc[m] += tg_h[m][r] * bv;
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < kSmallRows; ++m) {
    if (m < row_count) tg_red[sg][m][lane] = acc[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint vecs_per_row = kSmallAddBTN / 4u;
  for (uint v = tid; v < row_count * vecs_per_row; v += kSmallAddBTThreads) {
    const uint m = v / vecs_per_row;
    const uint c4 = (v % vecs_per_row) * 4u;
    const uint out_col = col0 + c4;
    if (out_col >= output_width) continue;
    const float4 acc4 = *reinterpret_cast<threadgroup const float4 *>(tg_red[0][m] + c4) +
                        *reinterpret_cast<threadgroup const float4 *>(tg_red[1][m] + c4) +
                        *reinterpret_cast<threadgroup const float4 *>(tg_red[2][m] + c4) +
                        *reinterpret_cast<threadgroup const float4 *>(tg_red[3][m] + c4);
    const float4 d = acc4 * scale;
    device bfloat *out_ptr = output + ulong(row0 + m) * output_stride + output_offset + out_col;
    if (out_col + 3u < output_width && is_aligned4_rw(out_ptr)) {
      add_scaled_bfloat4(out_ptr, d);
    } else {
      for (uint i = 0; i < 4u && out_col + i < output_width; ++i) {
        out_ptr[i] = bfloat(float(out_ptr[i]) + d[i]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Batched Tiled simdgroup_matrix Add B (both non-transposed and transposed B)
// ---------------------------------------------------------------------------
template <uint TM, uint TN>
union alignas(16) LoraAddBStage {
  struct {
    float h[TM * kTileKStride];
    float b[kTileBK * (TN + 4u)];
  } k;
  float out[TM * TN];
};

template <typename WeightT, uint TM, uint TN, bool TransposedB>
inline void lora_add_b_tiled_core(device const float *hidden,
                                  device const WeightT *b,
                                  device bfloat *output,
                                  uint rows,
                                  uint output_width,
                                  uint rank,
                                  uint hidden_stride,
                                  uint hidden_offset,
                                  uint output_stride,
                                  uint output_offset,
                                  float scale,
                                  uint col0,
                                  uint row0,
                                  uint tid,
                                  uint lane,
                                  uint sg,
                                  threadgroup LoraAddBStage<TM, TN> &stage) {
  if (row0 >= rows || col0 >= output_width) return;

  constexpr uint TN_STRIDE = TN + 4u;
  constexpr uint M_SUB = TM / 2u;
  constexpr uint N_SUB = TN / 2u;
  constexpr uint M_FRAGS = M_SUB / 8u;
  constexpr uint N_FRAGS = N_SUB / 8u;
  constexpr uint H_VECS = (TM * kTileBK) / (kTileThreads * 4u);
  constexpr uint B_VECS = (TN * kTileBK) / (kTileThreads * 4u);

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);

  float2 acc[M_FRAGS][N_FRAGS];
  #pragma unroll
  for (uint m = 0; m < M_FRAGS; ++m)
    #pragma unroll
    for (uint n = 0; n < N_FRAGS; ++n)
      acc[m][n] = float2(0.0f);

  const bool full_m = (row0 + TM <= rows);
  const bool full_n = (col0 + TN <= output_width);
  const bool h_aligned = ((ulong(hidden + ulong(row0) * hidden_stride + hidden_offset) & 15ul) == 0ul) &&
                         ((hidden_stride & 3u) == 0u);
  const bool b_aligned = TransposedB
      ? (((ulong(b + col0) & (4ul * sizeof(WeightT) - 1ul)) == 0ul) && ((output_width & 3u) == 0u))
      : (((ulong(b + ulong(col0) * rank) & (4ul * sizeof(WeightT) - 1ul)) == 0ul) && ((rank & 3u) == 0u));

  for (uint k0 = 0; k0 < rank; k0 += kTileBK) {
    const bool full_k = (k0 + kTileBK <= rank);

    if (full_k && full_m && h_aligned) {
      #pragma unroll
      for (uint s = 0; s < H_VECS; ++s) {
        const uint v = tid + s * kTileThreads;
        const uint m = v >> 3;
        const uint kk = (v & 7u) << 2;
        const float4 hv = *reinterpret_cast<device const float4 *>(
            hidden + ulong(row0 + m) * hidden_stride + hidden_offset + k0 + kk);
        *reinterpret_cast<threadgroup float4 *>(stage.k.h + m * kTileKStride + kk) = hv;
      }
    } else {
      for (uint idx = tid; idx < TM * kTileBK; idx += kTileThreads) {
        const uint m = idx / kTileBK;
        const uint kk = idx % kTileBK;
        stage.k.h[m * kTileKStride + kk] =
            (row0 + m < rows && k0 + kk < rank)
                ? hidden[ulong(row0 + m) * hidden_stride + hidden_offset + k0 + kk]
                : 0.0f;
      }
    }

    if (TransposedB) {
      if (full_k && full_n && b_aligned) {
        constexpr uint VECS_PER_K = TN / 4u;
        #pragma unroll
        for (uint s = 0; s < B_VECS; ++s) {
          const uint v = tid + s * kTileThreads;
          const uint kk = v / VECS_PER_K;
          const uint c4 = (v % VECS_PER_K) * 4u;
          const float4 bv = load_f4(b + ulong(k0 + kk) * output_width + col0 + c4);
          *reinterpret_cast<threadgroup float4 *>(stage.k.b + kk * TN_STRIDE + c4) = bv;
        }
      } else {
        for (uint idx = tid; idx < kTileBK * TN; idx += kTileThreads) {
          const uint kk = idx / TN;
          const uint c = idx % TN;
          stage.k.b[kk * TN_STRIDE + c] =
              (k0 + kk < rank && col0 + c < output_width)
                  ? float(b[ulong(k0 + kk) * output_width + col0 + c])
                  : 0.0f;
        }
      }
    } else {
      if (full_k && full_n && b_aligned) {
        #pragma unroll
        for (uint s = 0; s < B_VECS; ++s) {
          const uint v = tid + s * kTileThreads;
          const uint c = v >> 3;
          const uint kk = (v & 7u) << 2;
          const float4 bv = load_f4(b + ulong(col0 + c) * rank + k0 + kk);
          stage.k.b[(kk + 0u) * TN_STRIDE + c] = bv.x;
          stage.k.b[(kk + 1u) * TN_STRIDE + c] = bv.y;
          stage.k.b[(kk + 2u) * TN_STRIDE + c] = bv.z;
          stage.k.b[(kk + 3u) * TN_STRIDE + c] = bv.w;
        }
      } else {
        for (uint idx = tid; idx < TN * kTileBK; idx += kTileThreads) {
          const uint c = idx / kTileBK;
          const uint kk = idx % kTileBK;
          stage.k.b[kk * TN_STRIDE + c] =
              (col0 + c < output_width && k0 + kk < rank)
                  ? float(b[ulong(col0 + c) * rank + k0 + kk])
                  : 0.0f;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0; kk < kTileBK; kk += 8u) {
      float2 ah[M_FRAGS];
      float2 bb[N_FRAGS];
      #pragma unroll
      for (uint m = 0; m < M_FRAGS; ++m) {
        ah[m] = *reinterpret_cast<threadgroup const float2 *>(
            stage.k.h + (sg_m * M_SUB + m * 8u + l.fm) * kTileKStride + kk + l.fn);
      }
      #pragma unroll
      for (uint n = 0; n < N_FRAGS; ++n) {
        bb[n] = *reinterpret_cast<threadgroup const float2 *>(
            stage.k.b + (kk + l.fm) * TN_STRIDE + sg_n * N_SUB + n * 8u + l.fn);
      }
      #pragma unroll
      for (uint m = 0; m < M_FRAGS; ++m) {
        #pragma unroll
        for (uint n = 0; n < N_FRAGS; ++n) {
          sgmatrix::mma_acc<float>(acc[m][n], ah[m], bb[n]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint m = 0; m < M_FRAGS; ++m) {
    #pragma unroll
    for (uint n = 0; n < N_FRAGS; ++n) {
      *reinterpret_cast<threadgroup float2 *>(
          stage.out + (sg_m * M_SUB + m * 8u + l.fm) * TN + sg_n * N_SUB + n * 8u + l.fn) = acc[m][n];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint vecs_per_row = TN / 4u;
  for (uint v = tid; v < TM * vecs_per_row; v += kTileThreads) {
    const uint m = v / vecs_per_row;
    const uint c4 = (v % vecs_per_row) * 4u;
    const uint row = row0 + m;
    const uint col = col0 + c4;
    if (row >= rows || col >= output_width) continue;
    device bfloat *out_ptr = output + ulong(row) * output_stride + output_offset + col;
    const float4 d = (*reinterpret_cast<threadgroup const float4 *>(stage.out + m * TN + c4)) * scale;
    if (col + 3u < output_width && is_aligned4_rw(out_ptr)) {
      add_scaled_bfloat4(out_ptr, d);
    } else {
      for (uint i = 0; i < 4u && col + i < output_width; ++i) {
        out_ptr[i] = bfloat(float(out_ptr[i]) + d[i]);
      }
    }
  }
}

// Helper to resolve which batch slice owns `group.x` given tile width `TileN`.
inline uint resolve_batch_slice(constant LoraBatchParams &p, uint tile_x, uint tile_n, thread uint &local_tile_x) {
  uint slice = 0u;
  for (; slice + 1u < p.count; ++slice) {
    const uint tiles = (p.slices[slice].output_width + tile_n - 1u) / tile_n;
    if (tile_x < tiles) break;
    tile_x -= tiles;
  }
  local_tile_x = tile_x;
  return slice;
}

template <typename WeightT>
inline device const WeightT *select_b_ptr(uint slice,
                                          device const WeightT *b0,
                                          device const WeightT *b1,
                                          device const WeightT *b2) {
  return slice == 0u ? b0 : (slice == 1u ? b1 : b2);
}

} // namespace

#define LORA_KERNELS(Suffix, WeightT)                                                                    \
  kernel void lora_project_a_small_##Suffix(                                                             \
      device const bfloat *input [[buffer(0)]],                                                          \
      device const WeightT *a [[buffer(1)]],                                                             \
      device float *hidden [[buffer(2)]],                                                                \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup float partials[kSmallSimdgroups][kSmallRows][2];                                         \
    lora_project_a_small_impl(input, a, hidden, p, group, tid, lane, sg, partials);                      \
  }                                                                                                      \
  kernel void lora_project_a_##Suffix(                                                                   \
      device const bfloat *input [[buffer(0)]],                                                          \
      device const WeightT *a [[buffer(1)]],                                                             \
      device float *hidden [[buffer(2)]],                                                                \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraProjAStage<16u, 16u> stage;                                                          \
    lora_project_a_tiled_impl<WeightT, 16u, 16u, false>(                                                 \
        input, a, a, a, hidden, p.rows, p.input_width, p.input_stride, p.rank, nullptr,                  \
        group, tid, lane, sg, stage);                                                                    \
  }                                                                                                      \
  kernel void lora_project_a_m32n32_##Suffix(                                                            \
      device const bfloat *input [[buffer(0)]],                                                          \
      device const WeightT *a [[buffer(1)]],                                                             \
      device float *hidden [[buffer(2)]],                                                                \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraProjAStage<32u, 32u> stage;                                                          \
    lora_project_a_tiled_impl<WeightT, 32u, 32u, false>(                                                 \
        input, a, a, a, hidden, p.rows, p.input_width, p.input_stride, p.rank, nullptr,                  \
        group, tid, lane, sg, stage);                                                                    \
  }                                                                                                      \
  kernel void lora_project_a_batch_small_##Suffix(                                                       \
      device const bfloat *input [[buffer(0)]],                                                          \
      device const WeightT *a0 [[buffer(1)]],                                                            \
      device const WeightT *a1 [[buffer(2)]],                                                            \
      device const WeightT *a2 [[buffer(3)]],                                                            \
      device float *hidden [[buffer(4)]],                                                                \
      constant LoraBatchParams &p [[buffer(5)]],                                                         \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup float partials[kSmallSimdgroups][kSmallRows][2];                                         \
    lora_project_a_batch_small_impl(input, a0, a1, a2, hidden, p, group, tid, lane, sg, partials);       \
  }                                                                                                      \
  kernel void lora_project_a_batch_m32n32_##Suffix(                                                      \
      device const bfloat *input [[buffer(0)]],                                                          \
      device const WeightT *a0 [[buffer(1)]],                                                            \
      device const WeightT *a1 [[buffer(2)]],                                                            \
      device const WeightT *a2 [[buffer(3)]],                                                            \
      device float *hidden [[buffer(4)]],                                                                \
      constant LoraBatchParams &p [[buffer(5)]],                                                         \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraProjAStage<32u, 32u> stage;                                                          \
    lora_project_a_tiled_impl<WeightT, 32u, 32u, true>(                                                  \
        input, a0, a1, a2, hidden, p.rows, p.input_width, p.input_stride, p.total_rank, &p,              \
        group, tid, lane, sg, stage);                                                                    \
  }                                                                                                      \
  kernel void lora_add_b_small_##Suffix(                                                                 \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b [[buffer(1)]],                                                             \
      device bfloat *output [[buffer(2)]],                                                               \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]]) {                                                        \
    threadgroup float tg_h[kSmallRows][LORA_MAXIMUM_RANK];                                               \
    threadgroup float tg_out[kSmallRows][kSmallAddBN];                                                   \
    lora_add_b_small_core(hidden, b, output, p.rows, p.output_width, p.rank, p.rank, 0u,                 \
                          p.output_stride, p.output_offset, p.scale, group.x * kSmallAddBN,              \
                          group.y * kSmallRows, tid, tg_h, tg_out);                                      \
  }                                                                                                      \
  kernel void lora_add_b_##Suffix(                                                                       \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b [[buffer(1)]],                                                             \
      device bfloat *output [[buffer(2)]],                                                               \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraAddBStage<32u, 32u> stage;                                                           \
    lora_add_b_tiled_core<WeightT, 32u, 32u, false>(                                                     \
        hidden, b, output, p.rows, p.output_width, p.rank, p.rank, 0u,                                   \
        p.output_stride, p.output_offset, p.scale, group.x * 32u, group.y * 32u,                         \
        tid, lane, sg, stage);                                                                           \
  }                                                                                                      \
  kernel void lora_add_b_m32n64_##Suffix(                                                                \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b [[buffer(1)]],                                                             \
      device bfloat *output [[buffer(2)]],                                                               \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraAddBStage<32u, 64u> stage;                                                           \
    lora_add_b_tiled_core<WeightT, 32u, 64u, false>(                                                     \
        hidden, b, output, p.rows, p.output_width, p.rank, p.rank, 0u,                                   \
        p.output_stride, p.output_offset, p.scale, group.x * 64u, group.y * 32u,                         \
        tid, lane, sg, stage);                                                                           \
  }                                                                                                      \
  kernel void lora_add_b_t_small_##Suffix(                                                               \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b [[buffer(1)]],                                                             \
      device bfloat *output [[buffer(2)]],                                                               \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup float tg_h[kSmallRows][LORA_MAXIMUM_RANK];                                               \
    threadgroup float tg_red[4][kSmallRows][kSmallAddBTN];                                               \
    lora_add_b_t_small_core(hidden, b, output, p.rows, p.output_width, p.rank, p.rank, 0u,               \
                            p.output_stride, p.output_offset, p.scale, group.x * kSmallAddBTN,           \
                            group.y * kSmallRows, tid, lane, sg, tg_h, tg_red);                          \
  }                                                                                                      \
  kernel void lora_add_b_t_##Suffix(                                                                     \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b [[buffer(1)]],                                                             \
      device bfloat *output [[buffer(2)]],                                                               \
      constant LoraParams &p [[buffer(3)]],                                                              \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraAddBStage<32u, 64u> stage;                                                           \
    lora_add_b_tiled_core<WeightT, 32u, 64u, true>(                                                      \
        hidden, b, output, p.rows, p.output_width, p.rank, p.rank, 0u,                                   \
        p.output_stride, p.output_offset, p.scale, group.x * 64u, group.y * 32u,                         \
        tid, lane, sg, stage);                                                                           \
  }                                                                                                      \
  kernel void lora_add_b_batch_small_##Suffix(                                                           \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b0 [[buffer(1)]],                                                            \
      device const WeightT *b1 [[buffer(2)]],                                                            \
      device const WeightT *b2 [[buffer(3)]],                                                            \
      device bfloat *output [[buffer(4)]],                                                               \
      constant LoraBatchParams &p [[buffer(5)]],                                                         \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]]) {                                                        \
    threadgroup float tg_h[kSmallRows][LORA_MAXIMUM_RANK];                                               \
    threadgroup float tg_out[kSmallRows][kSmallAddBN];                                                   \
    uint local_tile_x = 0u;                                                                              \
    const uint s = resolve_batch_slice(p, group.x, kSmallAddBN, local_tile_x);                          \
    const LoraBatchSlice sl = p.slices[s];                                                               \
    lora_add_b_small_core(hidden, select_b_ptr(s, b0, b1, b2), output, p.rows, sl.output_width, sl.rank, \
                          p.total_rank, sl.rank_offset, p.output_stride, sl.output_offset, sl.scale,     \
                          local_tile_x * kSmallAddBN, group.y * kSmallRows, tid, tg_h, tg_out);         \
  }                                                                                                      \
  kernel void lora_add_b_batch_m32n64_##Suffix(                                                          \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b0 [[buffer(1)]],                                                            \
      device const WeightT *b1 [[buffer(2)]],                                                            \
      device const WeightT *b2 [[buffer(3)]],                                                            \
      device bfloat *output [[buffer(4)]],                                                               \
      constant LoraBatchParams &p [[buffer(5)]],                                                         \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraAddBStage<32u, 64u> stage;                                                           \
    uint local_tile_x = 0u;                                                                              \
    const uint s = resolve_batch_slice(p, group.x, 64u, local_tile_x);                                  \
    const LoraBatchSlice sl = p.slices[s];                                                               \
    lora_add_b_tiled_core<WeightT, 32u, 64u, false>(                                                     \
        hidden, select_b_ptr(s, b0, b1, b2), output, p.rows, sl.output_width, sl.rank,                  \
        p.total_rank, sl.rank_offset, p.output_stride, sl.output_offset, sl.scale,                       \
        local_tile_x * 64u, group.y * 32u, tid, lane, sg, stage);                                        \
  }                                                                                                      \
  kernel void lora_add_b_t_batch_small_##Suffix(                                                         \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b0 [[buffer(1)]],                                                            \
      device const WeightT *b1 [[buffer(2)]],                                                            \
      device const WeightT *b2 [[buffer(3)]],                                                            \
      device bfloat *output [[buffer(4)]],                                                               \
      constant LoraBatchParams &p [[buffer(5)]],                                                         \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup float tg_h[kSmallRows][LORA_MAXIMUM_RANK];                                               \
    threadgroup float tg_red[4][kSmallRows][kSmallAddBTN];                                               \
    uint local_tile_x = 0u;                                                                              \
    const uint s = resolve_batch_slice(p, group.x, kSmallAddBTN, local_tile_x);                         \
    const LoraBatchSlice sl = p.slices[s];                                                               \
    lora_add_b_t_small_core(hidden, select_b_ptr(s, b0, b1, b2), output, p.rows, sl.output_width,        \
                            sl.rank, p.total_rank, sl.rank_offset, p.output_stride, sl.output_offset,    \
                            sl.scale, local_tile_x * kSmallAddBTN, group.y * kSmallRows,                 \
                            tid, lane, sg, tg_h, tg_red);                                                \
  }                                                                                                      \
  kernel void lora_add_b_t_batch_m32n64_##Suffix(                                                        \
      device const float *hidden [[buffer(0)]],                                                          \
      device const WeightT *b0 [[buffer(1)]],                                                            \
      device const WeightT *b1 [[buffer(2)]],                                                            \
      device const WeightT *b2 [[buffer(3)]],                                                            \
      device bfloat *output [[buffer(4)]],                                                               \
      constant LoraBatchParams &p [[buffer(5)]],                                                         \
      uint2 group [[threadgroup_position_in_grid]],                                                      \
      uint tid [[thread_index_in_threadgroup]],                                                          \
      uint lane [[thread_index_in_simdgroup]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                      \
    threadgroup LoraAddBStage<32u, 64u> stage;                                                           \
    uint local_tile_x = 0u;                                                                              \
    const uint s = resolve_batch_slice(p, group.x, 64u, local_tile_x);                                  \
    const LoraBatchSlice sl = p.slices[s];                                                               \
    lora_add_b_tiled_core<WeightT, 32u, 64u, true>(                                                      \
        hidden, select_b_ptr(s, b0, b1, b2), output, p.rows, sl.output_width, sl.rank,                  \
        p.total_rank, sl.rank_offset, p.output_stride, sl.output_offset, sl.scale,                       \
        local_tile_x * 64u, group.y * 32u, tid, lane, sg, stage);                                        \
  }

LORA_KERNELS(bf16, bfloat)
LORA_KERNELS(f16, half)
LORA_KERNELS(f32, float)

#undef LORA_KERNELS
