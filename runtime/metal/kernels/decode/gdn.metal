#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/state_codec.h"

// Decode threadgroups are 256 threads: one simdgroup per row of the lane's
// block (its SplashLaneRows: its first row and up to Rows rows), two rows
// each in a 16-row kernel, in the prologue and the gate, and in the
// recurrence the head's 128 state rows strided over the eight simdgroups
// (each advances two of its sixteen rows at a time). A kernel holds up to
// Rows rows of each lane's block and of its pending path: eight, the
// threadgroup memory of all but a tree's operands (gdn_decode_transform) a
// layer's eight-row chains took before 16-row blocks, or sixteen, which took
// 13-19% longer over eight-row chains of the 27B's and 35B's GDN layers
// (DRAM-cold, an M6) for holding twice the memory.
//
// A threadgroup is one value head of one lane, so a layer is only 48 of them
// per lane and each one's chain of memory round trips sets the layer's time
// (below the state traffic's bandwidth bound at one lane on both families).
// The phases therefore hand each other their operands in threadgroup memory
// instead of device memory, issue their device loads before their stores
// (the scan loads the next rows' state before storing the current rows'),
// and the gate runs one simdgroup per row without barriers: over the 27B's 48
// layers with DRAM-cold states that takes 11-28% less time than the same
// phases through device memory, with the same bits.
//
// The block's rows are a tree (metal/abi/VerifyTree.h): a row's token follows
// the tokens of its path from the anchor, which its convolution reads and
// which its recurrent output advances the state through. A chain's rows run
// the sequential scan; a tree's rows each read the state before the block
// along their own path (gdn_decode_transform) without a state per row.
//
// Which of a step's rows a lane accepts is known only after the step, so the
// state a step writes is the one before its rows: it leaves every row on the
// lane's tape, and the lane's next step folds the accepted path's rows into
// the state before its own rows. A step reads and writes the state once. A
// fold alone (gdn_fold_phase) folds the first rows of a step's accepted path
// as that next step would, for the state of a page the path reaches.
constant uint kDecodeSimdgroups = 8;

// The k, v and gates of one value head's rows a lane folds into its state,
// up to Rows of them: a step's pending rows, or the rows a fold alone folds.
template <uint HeadDim, uint Rows> struct alignas(16) GdnPendingShared {
  bfloat keys[Rows * HeadDim];
  bfloat values[Rows * HeadDim];
  float decay[Rows];
  bfloat beta[Rows];
};

// Empty pending struct for Rows == 16, where pending rows fold directly from
// pending_tape so GdnDecodeShared<128, 16> fits <= 16 KiB (2 TGs/core).
// For Rows == 16, cache up to 5 pending rows (keys + values = 2560 B) in TG SRAM
// so GdnDecodeShared<128, 16> fits <= 16 KiB (2 TGs/core) while keeping common
// accepted lengths (1..5 tokens) 100% in TG memory; longer pending paths fall
// back to pending_tape for token >= kTapeCacheRows.
template <uint HeadDim, uint Rows, bool KeepPending> struct alignas(16) GdnPendingStorage {
  GdnPendingShared<HeadDim, Rows> storage;
};
template <uint HeadDim, uint Rows> struct alignas(16) GdnPendingStorage<HeadDim, Rows, false> {
  static constexpr constant uint kCacheRows = 5;
  bfloat keys[kCacheRows * HeadDim];
  bfloat values[kCacheRows * HeadDim];
  float decay[Rows];
  bfloat beta[Rows];
  uchar rows[Rows];
};

// The threadgroup operands of one value head: the rows' prepared q/k, the
// head's v (reused in-place for the recurrent output rows during scan), the
// gates and the rows' paths; a tree's coefficients of its rows
// (gdn_decode_transform), whose transformed queries then take the q/k rows'
// place; and for Rows <= 8 the pending rows in threadgroup memory (Rows=16
// folds directly from pending_tape so it stays <= 16 KiB). After scan,
// gdn_decode_gate reuses `queries` to stage Table16 pairs.
template <uint HeadDim, uint Rows> struct alignas(16) GdnDecodeShared {
  static_assert(Rows % kDecodeSimdgroups == 0 && Rows <= SPLASH_TARGET_VERIFY_ROWS && Rows <= 32,
                "whole rows a simdgroup, and a lane of the simdgroup a row");
  // The rows each simdgroup holds.
  static constexpr constant uint Passes = Rows / kDecodeSimdgroups;
  static constexpr constant bool HasPendingShared = (Rows <= SPLASH_GDN_NARROW_ROWS);
  bfloat queries[Rows * HeadDim];
  bfloat keys[Rows * HeadDim];
  bfloat values[Rows * HeadDim];
  float decay[Rows];
  bfloat beta[Rows];
  uint paths[Rows];
  float coefficients[Rows * Rows];
  GdnPendingStorage<HeadDim, Rows, HasPendingShared> pending;
};

// One layer's tape of one lane's step (metal/abi/GDN.h): the rows'
// convolution inputs, their k rows (each key head's) then v rows, decay and
// beta.
struct GdnTape {
  device bfloat *inputs;
  device bfloat *kv;
  device float *decay;
  device bfloat *beta;
};

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim>
inline GdnTape gdn_tape(device uchar *tape, ulong offset) {
  constexpr uint KvWidth = (KeyHeads + ValueHeads) * HeadDim;
  device uchar *layer = tape + offset;
  return {reinterpret_cast<device bfloat *>(layer),
          reinterpret_cast<device bfloat *>(layer + gdn_tape_kv_offset(ConvDim)),
          reinterpret_cast<device float *>(layer + gdn_tape_decay_offset(ConvDim, KvWidth)),
          reinterpret_cast<device bfloat *>(
              layer + gdn_tape_beta_offset(ConvDim, KvWidth, ValueHeads))};
}

// Tape row `row`, one value head's k, v and gates of it, to row `token` of
// threadgroup memory: one simdgroup per row, channels 4 * lane + 0..3.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows>
inline void gdn_load_pending(GdnTape tape, threadgroup GdnPendingShared<HeadDim, Rows> &pending, uint token,
                             uint row, uint value_head, uint lane) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  static_assert(HeadDim == 128, "four channels per lane");
  const uint vec_col = lane * 4;
  // The head's k and v columns of a tape row.
  const uint k_column = value_head / (ValueHeads / KeyHeads) * HeadDim + vec_col;
  const uint v_column = KeyWidth + value_head * HeadDim + vec_col;
  device const bfloat *kv_row = tape.kv + ulong(row) * KvWidth;
  *reinterpret_cast<threadgroup bfloat4 *>(pending.keys + token * HeadDim + vec_col) =
      *reinterpret_cast<device const bfloat4 *>(kv_row + k_column);
  *reinterpret_cast<threadgroup bfloat4 *>(pending.values + token * HeadDim + vec_col) =
      *reinterpret_cast<device const bfloat4 *>(kv_row + v_column);
  if (lane == 0) {
    pending.decay[token] = tape.decay[row * ValueHeads + value_head];
    pending.beta[token] = tape.beta[row * ValueHeads + value_head];
  }
}

// The path of a block row from the anchor (metal/abi/VerifyTree.h): its
// ancestors, of the rows before it.
inline uint gdn_decode_path(device const SplashTreeRow *tree, uint row) {
  return tree[row].ancestors & ((2u << row) - 1u);
}

// The `rows` rows' conv+SiLU, q/k RMS norms and gates for one value head.
// One simdgroup per row holds channels 32g + lane (g = 0..3). RMS reduction
// sums each 32-channel group, then adds the four partials in channel order.
// A row's convolution reads the inputs of its path's tokens before it: those
// in the block from its packed rows, those before it from `history`: the
// carried rows of the state the lane's pending path leaves, which also go to
// conv_state_out. q/k/v and the gates go to threadgroup memory for the
// recurrence, beside the pending rows' k, v and gates from their tape; the
// rows' convolution inputs, k, v and gates go to this step's tape, from which
// the lane's next step folds in the path it accepts, and the rows' paths to
// threadgroup memory for the recurrence. A simdgroup's rows past the block's
// write none of theirs, but the pending rows and the state's carried rows.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows>
inline void gdn_decode_prologue(
    device const bfloat *packed, device const bfloat *conv_weights,
    GdnConvHistory history, uint pending_path, device bfloat *conv_state_out,
    GdnTape pending_tape, GdnTape step_tape, device const SplashTreeRow *tree,
    uint rows, device const float *a_scale, device const bfloat *dt_bias,
    threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint value_head, uint lane,
    uint simd_group) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueWidth;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  constexpr uint Groups = HeadDim / 32;
  static_assert(HeadDim == 128, "four channels per lane");
  const uint key_head = value_head / HeadsPerKey;
  // The key head's q/k rows and conv carry are shared by HeadsPerKey value
  // heads; the first of them writes the shared copies.
  const bool shared_writer = value_head % HeadsPerKey == 0;
  const bool carrier = simd_group < Taps - 1;
  const uint q_channel = key_head * HeadDim + lane;
  const uint k_channel = KeyWidth + q_channel;
  const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
  const uint vec_col = lane * 4;
  const uint q_vec_channel = key_head * HeadDim + vec_col;
  const uint k_vec_channel = KeyWidth + q_vec_channel;
  const uint v_vec_channel = 2 * KeyWidth + value_head * HeadDim + vec_col;
  // The head's k and v columns of a tape row.
  const uint k_column = key_head * HeadDim + lane;
  const uint v_column = KeyWidth + value_head * HeadDim + lane;
  const uint pending_count = uint(popcount(pending_path));

  // The carried rows are loaded before the rows' passes and go to
  // conv_state_out after them: Apple9 miscompiles a carry loaded and stored
  // within the first pass (gdn-decode's "convolution carry mismatch" on the
  // 16-row kernels, an M4 under macOS 26.6), and stored before the passes too
  // the 35B's 8-row chains took 3.3% longer at one lane and the 27B's 1.0% at
  // four (an M5 Pro).
  bfloat4 carry_v{}, carry_q{}, carry_k{};
  if (carrier) {
    device const bfloat *hist_row = history.row_of[simd_group];
    carry_v = *reinterpret_cast<device const bfloat4 *>(hist_row + v_vec_channel);
    if (shared_writer) {
      carry_q = *reinterpret_cast<device const bfloat4 *>(hist_row + q_vec_channel);
      carry_k = *reinterpret_cast<device const bfloat4 *>(hist_row + k_vec_channel);
    }
  }
  for (uint pass = 0; pass < GdnDecodeShared<HeadDim, Rows>::Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    // Pending row `token` is the pending path's row at that depth.
    if (token < pending_count) {
      const uint pending_row = splash_path_row(pending_path, token);
      if constexpr (GdnDecodeShared<HeadDim, Rows>::HasPendingShared) {
        gdn_load_pending<KeyHeads, ValueHeads, HeadDim, Rows>(
            pending_tape, shared.pending.storage, token, pending_row, value_head, lane);
      } else {
        if (token < GdnPendingStorage<HeadDim, Rows, false>::kCacheRows) {
          device const bfloat *kv_row = pending_tape.kv + ulong(pending_row) * KvWidth;
          *reinterpret_cast<threadgroup bfloat4 *>(shared.pending.keys + token * HeadDim + vec_col) =
              *reinterpret_cast<device const bfloat4 *>(kv_row + q_vec_channel);
          *reinterpret_cast<threadgroup bfloat4 *>(shared.pending.values + token * HeadDim + vec_col) =
              *reinterpret_cast<device const bfloat4 *>(kv_row + KeyWidth + value_head * HeadDim + vec_col);
        }
        if (lane == 0) {
          shared.pending.decay[token] = pending_tape.decay[pending_row * ValueHeads + value_head];
          shared.pending.beta[token] = pending_tape.beta[pending_row * ValueHeads + value_head];
          shared.pending.rows[token] = uchar(pending_row);
        }
      }
    }

    // A simdgroup past the block's rows computes the block's last row again
    // and writes none of it: it reads no packed row of the next block's, or
    // past the last block's end. Every simdgroup computes a row because the
    // prologue that skipped those rows' work around its reductions computed
    // wrong tape rows and gates on Apple9 (an M4 under macOS 26.6, at eight
    // rows a block, which skip nothing), though not on Apple10.
    const uint computed = min(token, rows - 1);
    const bool writes = token < rows;
    // The block rows of the row's last Taps path tokens, its own last, and
    // its depth, at which its convolution taps the history.
    const uint path = gdn_decode_path(tree, computed);
    uint path_rows[Taps];
    for (uint tap = Taps, up = path; tap-- > 0;) {
      path_rows[tap] = up ? 31 - clz(up) : 0;
      up &= ~(1u << path_rows[tap]);
    }
    const GdnConvTaps taps = gdn_conv_taps(packed, PackedWidth, history, popcount(path) - 1, path_rows);
    float q[Groups], k[Groups];
    bfloat v[Groups];
    for (uint g = 0; g < Groups; ++g) {
      q[g] = float(gdn_conv_silu(taps, conv_weights, q_channel + 32 * g));
      k[g] = float(gdn_conv_silu(taps, conv_weights, k_channel + 32 * g));
      v[g] = gdn_conv_silu(taps, conv_weights, v_channel + 32 * g);
    }
    GdnGates gates{};
    if (lane == 0)
      gates = gdn_gates(packed + computed * PackedWidth, dt_bias, a_scale,
                        BOffset, AOffset, value_head);
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint g = 0; g < Groups; ++g) {
      q_sum += simd_sum(q[g] * q[g]);
      k_sum += simd_sum(k[g] * k[g]);
    }
    const float q_scale = rsqrt(q_sum / HeadDim + kRmsEpsilon);
    const float k_scale = rsqrt(k_sum / HeadDim + kRmsEpsilon);
    if (writes) {
      device const bfloat *inputs = packed + computed * PackedWidth;
      device bfloat *tape_inputs = step_tape.inputs + token * ConvDim;
      *reinterpret_cast<device bfloat4 *>(tape_inputs + v_vec_channel) =
          *reinterpret_cast<device const bfloat4 *>(inputs + v_vec_channel);
      if (shared_writer) {
        *reinterpret_cast<device bfloat4 *>(tape_inputs + q_vec_channel) =
            *reinterpret_cast<device const bfloat4 *>(inputs + q_vec_channel);
        *reinterpret_cast<device bfloat4 *>(tape_inputs + k_vec_channel) =
            *reinterpret_cast<device const bfloat4 *>(inputs + k_vec_channel);
      }
      for (uint g = 0; g < Groups; ++g) {
        const uint dim = 32 * g + lane;
        const bfloat query = bfloat(float(bfloat(q[g] * q_scale)) * 0.0078125f);
        const bfloat key = bfloat(float(bfloat(k[g] * k_scale)) * 0.08838834765f);
        shared.queries[token * HeadDim + dim] = query;
        shared.keys[token * HeadDim + dim] = key;
        shared.values[token * HeadDim + dim] = v[g];
        step_tape.kv[token * KvWidth + v_column + 32 * g] = v[g];
        if (shared_writer)
          step_tape.kv[token * KvWidth + k_column + 32 * g] = key;
      }
    }
    if (lane == 0 && writes) {
      const uint gate_index = token * ValueHeads + value_head;
      step_tape.beta[gate_index] = gates.beta;
      step_tape.decay[gate_index] = gates.decay;
      shared.beta[token] = gates.beta;
      shared.decay[token] = gates.decay;
      shared.paths[token] = path;
    }
  }
  if (carrier) {
    device bfloat *carry_out = conv_state_out + simd_group * ConvDim;
    *reinterpret_cast<device bfloat4 *>(carry_out + v_vec_channel) = carry_v;
    if (shared_writer) {
      *reinterpret_cast<device bfloat4 *>(carry_out + q_vec_channel) = carry_q;
      *reinterpret_cast<device bfloat4 *>(carry_out + k_vec_channel) = carry_k;
    }
  }
}

// Folds the first `rows` rows of `pending` into RowsInFlight state rows of a
// value head (rows value_dim, four fp32 columns per lane), each in the decay,
// memory, delta, update operation order: the same arithmetic wherever a
// lane's rows are folded, a step's pending ones or a fold's alone.
template <uint HeadDim, uint Rows, uint RowsInFlight>
inline void gdn_fold_rows(thread float4 (&state)[RowsInFlight],
                          threadgroup const GdnPendingShared<HeadDim, Rows> &pending,
                          uint rows, thread const uint (&value_dim)[RowsInFlight],
                          uint lane) {
  for (uint token = 0; token < rows; ++token) {
    const float d = pending.decay[token];
    const float b = float(pending.beta[token]);
    const float4 k = float4(*reinterpret_cast<threadgroup const bfloat4 *>(
        pending.keys + token * HeadDim + lane * 4));
    float memory[RowsInFlight];
    for (uint r = 0; r < RowsInFlight; ++r) {
      state[r] *= d;
      float m = state[r].x * k.x;
      m = fma(state[r].y, k.y, m);
      m = fma(state[r].z, k.z, m);
      m = fma(state[r].w, k.w, m);
      memory[r] = simd_sum(m);
    }
    threadgroup const bfloat *v_row = pending.values + token * HeadDim;
    for (uint r = 0; r < RowsInFlight; ++r) {
      const float delta = (float(v_row[value_dim[r]]) - memory[r]) * b;
      state[r] = fma(k, delta, state[r]);
    }
  }
}

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows, uint RowsInFlight>
inline void gdn_fold_tape_rows(thread float4 (&state)[RowsInFlight],
                               GdnTape pending_tape,
                               threadgroup const GdnPendingStorage<HeadDim, Rows, false> &pending_meta,
                               uint pending, uint value_head,
                               thread const uint (&value_dim)[RowsInFlight], uint lane) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  constexpr uint CacheRows = GdnPendingStorage<HeadDim, Rows, false>::kCacheRows;
  const uint k_base = value_head / (ValueHeads / KeyHeads) * HeadDim + lane * 4;
  const uint v_base = KeyWidth + value_head * HeadDim;
  for (uint token = 0; token < pending; ++token) {
    const float d = pending_meta.decay[token];
    const float b = float(pending_meta.beta[token]);
    const bool cached = token < CacheRows;
    const uint row = pending_meta.rows[token];
    const float4 k_val = cached
        ? float4(*reinterpret_cast<threadgroup const bfloat4 *>(pending_meta.keys + token * HeadDim + lane * 4))
        : float4(*reinterpret_cast<device const vec<bfloat, 4> *>(pending_tape.kv + row * KvWidth + k_base));
    float memory[RowsInFlight];
    for (uint r = 0; r < RowsInFlight; ++r) {
      state[r] *= d;
      float m = state[r].x * k_val.x;
      m = fma(state[r].y, k_val.y, m);
      m = fma(state[r].z, k_val.z, m);
      m = fma(state[r].w, k_val.w, m);
      memory[r] = simd_sum(m);
    }
    device const bfloat *v_row = pending_tape.kv + row * KvWidth + v_base;
    for (uint r = 0; r < RowsInFlight; ++r) {
      const float v_val = cached ? float(pending_meta.values[token * HeadDim + value_dim[r]])
                                 : float(v_row[value_dim[r]]);
      const float delta = (v_val - memory[r]) * b;
      state[r] = fma(k_val, delta, state[r]);
    }
  }
}

// Delta-rule recurrence over 128 state rows, four fp32 columns per lane.
// RowsInFlight rows advance together to overlap their reductions and
// arithmetic. The pending rows advance the incoming state to the committed
// one, which goes to state_out; the block's `rows` rows then advance it only
// for their outputs, which overwrite each batch's `shared.values` rows in
// place for the gate after preloading this batch's v into registers.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows, uint RowsInFlight, bool Tree, class State>
inline void gdn_decode_scan(device const State *state_in,
                            device State *state_out,
                            GdnTape pending_tape,
                            threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                            uint pending, uint rows, uint value_head,
                            uint lane, uint simd_group) {
  constexpr uint Batches = HeadDim / kDecodeSimdgroups;
  constexpr ulong RowStride = ulong(kDecodeSimdgroups) * HeadDim;
  constexpr ulong BatchStride = ulong(RowsInFlight) * RowStride;
  static_assert(Batches % RowsInFlight == 0, "rows in flight tile the head");
  const ulong head_lane_base = (ulong(value_head) * HeadDim + simd_group) * HeadDim + lane * 4;
  device const State *in_row = state_in + head_lane_base;
  device State *out_row = state_out + head_lane_base;
  threadgroup const float *transformed =
      reinterpret_cast<threadgroup const float *>(shared.queries);
  const bool tape_fallback = !GdnDecodeShared<HeadDim, Rows>::HasPendingShared &&
                             pending > GdnPendingStorage<HeadDim, Rows, false>::kCacheRows;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  const uint k_base = value_head / (ValueHeads / KeyHeads) * HeadDim + lane * 4;
  const uint v_base = KeyWidth + value_head * HeadDim;
  const uint tree_row = lane % Rows;
  const bool tree_lane = lane < Rows;
  float4 state[RowsInFlight];
  for (uint r = 0; r < RowsInFlight; ++r)
    state[r] = float4(*reinterpret_cast<device const vec<State, 4> *>(in_row + r * RowStride));
  uint value_dim[RowsInFlight];
  for (uint r = 0; r < RowsInFlight; ++r)
    value_dim[r] = r * kDecodeSimdgroups + simd_group;
  for (uint batch = 0; batch < Batches; batch += RowsInFlight) {
    if constexpr (GdnDecodeShared<HeadDim, Rows>::HasPendingShared) {
      gdn_fold_rows<HeadDim, Rows, RowsInFlight>(state, shared.pending.storage, pending, value_dim, lane);
    } else if (pending) {
      constexpr uint CacheRows = GdnPendingStorage<HeadDim, Rows, false>::kCacheRows;
      const uint cached_count = min(pending, CacheRows);
      for (uint token = 0; token < cached_count; ++token) {
        const float d = shared.pending.decay[token];
        const float b = float(shared.pending.beta[token]);
        const float4 k = float4(*reinterpret_cast<threadgroup const bfloat4 *>(
            shared.pending.keys + token * HeadDim + lane * 4));
        float memory[RowsInFlight];
        for (uint r = 0; r < RowsInFlight; ++r) {
          state[r] *= d;
          float m = state[r].x * k.x;
          m = fma(state[r].y, k.y, m);
          m = fma(state[r].z, k.z, m);
          m = fma(state[r].w, k.w, m);
          memory[r] = simd_sum(m);
        }
        threadgroup const bfloat *v_row = shared.pending.values + token * HeadDim;
        for (uint r = 0; r < RowsInFlight; ++r) {
          const float delta = (float(v_row[value_dim[r]]) - memory[r]) * b;
          state[r] = fma(k, delta, state[r]);
        }
      }
      if (tape_fallback) {
        for (uint token = CacheRows; token < pending; ++token) {
          const uint row = shared.pending.rows[token];
          const float d = shared.pending.decay[token];
          const float b = float(shared.pending.beta[token]);
          const float4 k_val = float4(*reinterpret_cast<device const vec<bfloat, 4> *>(
              pending_tape.kv + row * KvWidth + k_base));
          float memory[RowsInFlight];
          for (uint r = 0; r < RowsInFlight; ++r) {
            state[r] *= d;
            float m = state[r].x * k_val.x;
            m = fma(state[r].y, k_val.y, m);
            m = fma(state[r].z, k_val.z, m);
            m = fma(state[r].w, k_val.w, m);
            memory[r] = simd_sum(m);
          }
          device const bfloat *v_row = pending_tape.kv + row * KvWidth + v_base;
          for (uint r = 0; r < RowsInFlight; ++r) {
            const float delta = (float(v_row[value_dim[r]]) - memory[r]) * b;
            state[r] = fma(k_val, delta, state[r]);
          }
        }
      }
    }
    float4 upcoming[RowsInFlight] = {};
    if (batch + RowsInFlight < Batches) {
      for (uint r = 0; r < RowsInFlight; ++r)
        upcoming[r] = float4(*reinterpret_cast<device const vec<State, 4> *>(
            in_row + BatchStride + r * RowStride));
    }
    for (uint r = 0; r < RowsInFlight; ++r)
      *reinterpret_cast<device vec<State, 4> *>(out_row + r * RowStride) = vec<State, 4>(state[r]);
    float lane_values[RowsInFlight];
    if constexpr (Tree)
      for (uint r = 0; r < RowsInFlight; ++r)
        lane_values[r] = float(shared.values[tree_row * HeadDim + value_dim[r]]);
    for (uint token = 0; token < Rows; ++token) {
      if (token == rows)
        break;
      float result[RowsInFlight];
      if constexpr (Tree) {
        const float4 q = *reinterpret_cast<threadgroup const float4 *>(transformed + token * HeadDim + lane * 4);
        const bool on_path = tree_lane && ((shared.paths[token] >> tree_row) & 1);
        const float coefficient = shared.coefficients[token * Rows + tree_row];
        for (uint r = 0; r < RowsInFlight; ++r) {
          float res = on_path ? coefficient * lane_values[r] : 0.0f;
          res = fma(state[r].x, q.x, res);
          res = fma(state[r].y, q.y, res);
          res = fma(state[r].z, q.z, res);
          res = fma(state[r].w, q.w, res);
          result[r] = simd_sum(res);
        }
      } else {
        const float d = shared.decay[token];
        const float b = float(shared.beta[token]);
        const float4 k = float4(*reinterpret_cast<threadgroup const bfloat4 *>(
            shared.keys + token * HeadDim + lane * 4));
        float memory[RowsInFlight];
        for (uint r = 0; r < RowsInFlight; ++r) {
          state[r] *= d;
          float m = state[r].x * k.x;
          m = fma(state[r].y, k.y, m);
          m = fma(state[r].z, k.z, m);
          m = fma(state[r].w, k.w, m);
          memory[r] = simd_sum(m);
        }
        const float4 q = float4(*reinterpret_cast<threadgroup const bfloat4 *>(
            shared.queries + token * HeadDim + lane * 4));
        threadgroup const bfloat *v_row = shared.values + token * HeadDim;
        for (uint r = 0; r < RowsInFlight; ++r) {
          const float delta = (float(v_row[value_dim[r]]) - memory[r]) * b;
          state[r] = fma(k, delta, state[r]);
          float res = state[r].x * q.x;
          res = fma(state[r].y, q.y, res);
          res = fma(state[r].z, q.z, res);
          res = fma(state[r].w, q.w, res);
          result[r] = simd_sum(res);
        }
      }
      if (lane == 0) {
        threadgroup bfloat *out_values = shared.values + token * HeadDim;
        for (uint r = 0; r < RowsInFlight; ++r)
          out_values[value_dim[r]] = bfloat(result[r]);
      }
    }
    in_row += BatchStride;
    out_row += BatchStride;
    for (uint r = 0; r < RowsInFlight; ++r) {
      state[r] = upcoming[r];
      value_dim[r] += RowsInFlight * kDecodeSimdgroups;
    }
  }
}

// Whether the block's `rows` rows are a chain, each row's parent the row
// before it, from their paths the prologue left. Every simdgroup reads the
// same paths, so every thread takes the same branch on it.
template <uint HeadDim, uint Rows>
inline bool gdn_decode_chain(threadgroup const GdnDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane) {
  return simd_all(lane >= rows || shared.paths[lane] == (2u << lane) - 1u);
}

// A tree row's output from the state before the block's rows: with S_j the
// state after the j-th token of its path (S_-1 the committed state), each
// token's update S_j = d_j S_j-1 (I - b_j k_j k_j^T) + b_j v_j k_j^T gives
// S_j z = S_j-1 (d_j (z - c k_j)) + c v_j for c = b_j (k_j . z), so the
// row's output S_D q = S_-1 z_-1 + sum_j c_j v_j, where z_D = q and z_j-1 =
// d_j (z_j - c_j k_j), going up the path from the row to the anchor. One
// simdgroup per row transforms its query: its path, the coefficient of each
// of its rows (zero for the others) and its transformed query z_-1, which
// takes the q/k rows' place once every row read them, go to threadgroup
// memory for gdn_decode_scan.
template <uint HeadDim, uint Rows>
inline void gdn_decode_transform(threadgroup GdnDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane,
                                 uint simd_group) {
  constexpr uint Passes = GdnDecodeShared<HeadDim, Rows>::Passes;
  float4 z[Passes];
  float coefficient[Passes];
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    coefficient[pass] = 0.0f;
    if (token >= rows)
      continue;
    const uint path = shared.paths[token];
    z[pass] = float4(*reinterpret_cast<threadgroup const bfloat4 *>(
        shared.queries + token * HeadDim + lane * 4));
    for (uint up = path; up;) {
      const uint row = 31 - clz(up);
      up &= ~(1u << row);
      const float4 k = float4(*reinterpret_cast<threadgroup const bfloat4 *>(
          shared.keys + row * HeadDim + lane * 4));
      float product = k.x * z[pass].x;
      product = fma(k.y, z[pass].y, product);
      product = fma(k.z, z[pass].z, product);
      product = fma(k.w, z[pass].w, product);
      const float c = float(shared.beta[row]) * simd_sum(product);
      const float d = shared.decay[row];
      z[pass] = d * (z[pass] - c * k);
      if (lane == row)
        coefficient[pass] = c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *transformed = reinterpret_cast<threadgroup float *>(shared.queries);
  static_assert(sizeof(shared.queries) + sizeof(shared.keys) == Rows * HeadDim * sizeof(float),
                "the transformed queries take the q/k rows' place");
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    if (token >= rows)
      continue;
    *reinterpret_cast<threadgroup float4 *>(transformed + token * HeadDim + lane * 4) = z[pass];
    if (lane < Rows)
      shared.coefficients[token * Rows + lane] = coefficient[pass];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Gated RMSNorm of one row's recurrent output for this value head, one
// simdgroup per row with dimensions 32g + lane: the lane assignment and the
// channel-order sum of the four simd_sum partials reproduce the prefill gate,
// gdn_gate_phase, whose four simdgroups add their partials in that order.
// Reassociation is off and the operations are written in the order the
// compiler emits for gdn_gate_phase, so the rows are bitwise the same: with
// fast-math reassociation this shape rounded about one output in 10^5
// differently. Leaves the gated row in shared.rows for the out-projection
// table.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, class W>
inline void gdn_decode_gate(threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
                            device const bfloat *packed,
                            device const W *norm_weight, device bfloat *hidden,
                            uint output_head, bool sigmoid_gate, uint value_head, uint lane,
                            uint token, bool write_table) {
#pragma clang fp reassociate(off)
  constexpr uint Groups = HeadDim / 32;
  constexpr uint ZOffset = ConvDim;
  const ulong row = ulong(token) * ValueHeads;
  const ulong hidden_base = (row + output_head) * HeadDim;
  bfloat gate[Groups];
  W weight[Groups];
  float value[Groups];
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    gate[g] = packed[token * PackedWidth + ZOffset + value_head * HeadDim + dim];
    weight[g] = norm_weight[dim];
    value[g] = float(shared.values[token * HeadDim + dim]);
  }
  float total = 0.0f;
  for (uint g = 0; g < Groups; ++g)
    total += simd_sum(value[g] * value[g]);
  const float inverse = rsqrt(total / HeadDim + kRmsEpsilon);
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    const bfloat normalized = bfloat((value[g] * inverse) * float(weight[g]));
    const float z = float(gate[g]);
    // Qwen3.5 gates by silu(z), the Qwen4 architecture by sigmoid(z).
    const bfloat gated = bfloat((float(normalized) * (sigmoid_gate ? 1.0f : z)) /
                                (1.0f + fast::exp2(-1.44269504089f * z)));
    hidden[hidden_base + dim] = gated;
    if (write_table)
      shared.queries[token * HeadDim + dim] = gated;
  }
}

// Grid {value heads, lanes}.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, uint RowsInFlight, class Table, class W, class State>
inline void gdn_decode_batch_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    constant ulong *state_tables, device uchar *tape, device const float *a_scale,
    device const bfloat *dt_bias,
    device const W *gdn_norm_weight, device bfloat *gdn_hidden,
    device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, constant GDNDecodeBatchParams &params,
    uint2 group, uint lane, uint simd_group,
    threadgroup GdnDecodeShared<HeadDim, Rows> &shared,
    device bfloat *table, device float *sums) {
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  const uint batch = group.y;
  device const uchar *current = lane_address<const uchar>(state_tables, batch);
  device uchar *next = lane_address<uchar>(state_tables, params.lanes + batch);
  // The lane's block of the step's rows.
  const uint first_row = lane_rows[batch].first;
  const uint rows = lane_rows[batch].rows;
  packed += ulong(first_row) * PackedWidth;

  const uint pending_path = params.pending_path[batch];
  const uint pending = popcount(pending_path);
  const GdnTape pending_tape =
      gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(tape, params.pending_tape[batch]);
  {
    device const bfloat *conv_state_in =
        reinterpret_cast<device const bfloat *>(
            current + ulong(params.layer) * params.conv_layer_bytes);
    device bfloat *conv_state_out = reinterpret_cast<device bfloat *>(
        next + ulong(params.layer) * params.conv_layer_bytes);
    const GdnTape step_tape =
        gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(tape, params.step_tape[batch]);
    const GdnConvHistory history =
        gdn_conv_history(conv_state_in, pending_tape.inputs, ConvDim, ConvDim, pending, pending_path);
    gdn_decode_prologue<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows>(
        packed, conv_weights, history, pending_path, conv_state_out, pending_tape, step_tape, tree + first_row,
        rows, a_scale, dt_bias, shared, group.x, lane, simd_group);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    device const State *state_in = reinterpret_cast<device const State *>(
        current + params.convolution_state_bytes +
        ulong(params.layer) * params.recurrent_layer_bytes);
    device State *state_out = reinterpret_cast<device State *>(
        next + params.convolution_state_bytes +
        ulong(params.layer) * params.recurrent_layer_bytes);
    if (gdn_decode_chain(shared, rows, lane)) {
      gdn_decode_scan<KeyHeads, ValueHeads, HeadDim, Rows, RowsInFlight, false, State>(
          state_in, state_out, pending_tape, shared, pending, rows, group.x, lane, simd_group);
    } else {
      gdn_decode_transform<HeadDim, Rows>(shared, rows, lane, simd_group);
      gdn_decode_scan<KeyHeads, ValueHeads, HeadDim, Rows, RowsInFlight, true, State>(
          state_in, state_out, pending_tape, shared, pending, rows, group.x, lane, simd_group);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The gate and the table need no barrier past here: a simdgroup's rows
  // past the block's are done.
  device bfloat *lane_hidden = gdn_hidden + ulong(first_row) * ValueWidth;
  const bool tiled = (params.flags & GDN_TILED_HEADS) != 0;
  const bool sigmoid_gate = (params.flags & GDN_SIGMOID_GATE) != 0;
  const uint head = gdn_output_head<KeyHeads, ValueHeads>(group.x, tiled);
  for (uint pass = 0; pass < GdnDecodeShared<HeadDim, Rows>::Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    if (token >= rows)
      return;
    gdn_decode_gate<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows>(
        shared, packed, gdn_norm_weight, lane_hidden, head,
        sigmoid_gate, group.x, lane, token, table != nullptr);
    if (table) {
      // Each group owns this head for the block's rows; each simdgroup
      // writes the table of the row it just gated, in the table tile that
      // holds the row (blocks may share a tile, each writing its own rows of
      // it).
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint row = first_row + token;
      const uint tile = row / gguf_sg::kRows;
      for (uint g = 0; g < HeadDim / 64; ++g) {
        const uint column = head * HeadDim + g * 64 + 2 * lane;
        const uint local = token * HeadDim + g * 64 + 2 * lane;
        Table::write(table + ulong(tile) * ValueWidth * gguf_sg::kRows,
                     sums + ulong(tile) * Table::sums_per_tile(ValueWidth), ValueWidth,
                     column / 64, row % gguf_sg::kRows, lane, shared.queries[local], shared.queries[local + 1]);
      }
    }
  }
}

// A lane's state after the first `rows` rows of the path it accepted of its
// step (`retained_rows`, the row mask its acceptance wrote, metal/abi/
// VerifyTree.h), the one its next step folds when the lane retained exactly
// those, of one value head of one layer: those rows of the step's tape folded
// into the state before them (the cell the step wrote, `state`), and the
// convolution rows they leave, as the next step's prologue carries them, in
// `fold`, a cached state's cell: the rows at the lane cell's offsets, the
// recurrent state as the codes ops::StateCodec makes of it as the lane's
// cell would store it (the codec's arithmetic, common/state_codec.h, on the
// values the scan's lanes hold), or as the lane's cell would hold it with
// Exact (--cached-states exact). Nothing when the path holds fewer rows.
// Grid {value heads, layers}.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint RowsInFlight, class State, bool Exact = false>
inline void gdn_fold_phase(device const uchar *state, device uchar *fold,
                           device uchar *tape, device const uint *retained_rows,
                           constant GDNFoldParams &params, uint2 group,
                           uint lane, uint simd_group,
                           threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> &pending) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  constexpr uint Batches = HeadDim / kDecodeSimdgroups;
  const uint rows = params.rows, path = retained_rows[0];
  if (uint(popcount(path)) < rows)
    return;
  const uint value_head = group.x, layer = group.y;
  const GdnTape step = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      tape, params.step_tape +
                ulong(layer) * gdn_tape_layer_bytes(ConvDim, KvWidth, ValueHeads));
  for (uint token = simd_group; token < rows; token += kDecodeSimdgroups)
    gdn_load_pending<KeyHeads, ValueHeads, HeadDim, SPLASH_TARGET_VERIFY_ROWS>(
        step, pending, token, splash_path_row(path, token), value_head, lane);
  // The head's v channels, and its key head's q and k channels from the first
  // of the key head's value heads.
  if (simd_group < SPLASH_GDN_CONVOLUTION_TAPS - 1) {
    const GdnConvHistory history = gdn_conv_history(
        reinterpret_cast<device const bfloat *>(state + ulong(layer) * params.conv_layer_bytes), step.inputs,
        ConvDim, ConvDim, rows, path);
    device bfloat *carried =
        reinterpret_cast<device bfloat *>(fold + ulong(layer) * params.conv_layer_bytes) +
        simd_group * ConvDim;
    const uint q_channel = value_head / HeadsPerKey * HeadDim + lane;
    const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
    for (uint g = 0; g < HeadDim / 32; ++g) {
      carried[v_channel + 32 * g] = history.at(simd_group, v_channel + 32 * g);
      if (value_head % HeadsPerKey == 0) {
        carried[q_channel + 32 * g] = history.at(simd_group, q_channel + 32 * g);
        carried[KeyWidth + q_channel + 32 * g] =
            history.at(simd_group, KeyWidth + q_channel + 32 * g);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const State *state_in = reinterpret_cast<device const State *>(
      state + params.convolution_state_bytes + ulong(layer) * params.recurrent_layer_bytes);
  device char *codes = reinterpret_cast<device char *>(fold + params.convolution_state_bytes +
                                                       ulong(layer) * params.codes_layer_bytes);
  device bfloat *scales =
      reinterpret_cast<device bfloat *>(codes + state_codec_scales_offset(ValueHeads * HeadDim, HeadDim));
  const auto base = [&](uint value_dim) {
    return (ulong(value_head) * HeadDim + value_dim) * HeadDim + lane * 4;
  };
  for (uint batch = 0; batch < Batches; batch += RowsInFlight) {
    uint value_dim[RowsInFlight];
    float4 values[RowsInFlight];
    for (uint r = 0; r < RowsInFlight; ++r) {
      value_dim[r] = (batch + r) * kDecodeSimdgroups + simd_group;
      values[r] = float4(*reinterpret_cast<device const vec<State, 4> *>(state_in + base(value_dim[r])));
    }
    gdn_fold_rows<HeadDim, SPLASH_TARGET_VERIFY_ROWS, RowsInFlight>(values, pending, rows, value_dim, lane);
    for (uint r = 0; r < RowsInFlight; ++r)
      if (Exact)
        *reinterpret_cast<device vec<State, 4> *>(reinterpret_cast<device State *>(codes) + base(value_dim[r])) =
            vec<State, 4>(values[r]);
      else {
        float quad[4] = {values[r].x, values[r].y, values[r].z, values[r].w};
        state_code_quad<State>(quad, codes + base(value_dim[r]),
                               scales + base(value_dim[r]) / SPLASH_STATE_CODEC_BLOCK, lane);
      }
  }
}

// W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
// tree: the step's tree rows, a lane's block's from its first row;
// lane_rows: each lane's block.
#define GDN_DECODE_BUFFERS(W) \
    device const bfloat *packed [[buffer(0)]], \
    device const bfloat *conv_weights [[buffer(1)]], \
    device uchar *tape [[buffer(2)]], device const float *a_scale [[buffer(3)]], \
    device const bfloat *dt_bias [[buffer(4)]], device const W *gdn_norm_weight [[buffer(5)]], \
    device bfloat *gdn_hidden [[buffer(6)]], device const SplashTreeRow *tree [[buffer(7)]], \
    device const SplashLaneRows *lane_rows [[buffer(8)]]
#define GDN_DECODE_THREADS \
    uint2 group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]
#define GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State) \
    threadgroup GdnDecodeShared<HeadDim, Rows> shared; \
    gdn_decode_batch_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, 4, Layout, W, State>( \
        packed, conv_weights, state_tables, tape, a_scale, dt_bias, \
        gdn_norm_weight, gdn_hidden, tree, lane_rows, params, group, lane, simd_group, shared, \
        table, sums);
// Entries without a table pass null pointers, which skip the write; their Layout only completes the template.
#define GDN_DECODE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, W, State) \
  kernel void Name(GDN_DECODE_BUFFERS(W), \
      constant GDNDecodeBatchParams &params [[buffer(9)]], \
      constant ulong *state_tables [[buffer(10)]], GDN_DECODE_THREADS) { \
    GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, nullptr, nullptr, gguf_sg::Table16, W, \
                    State) \
  }
// The out-projection's table (Layout: gguf_sg::Table16).
#define GDN_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, State) \
  kernel void Name(GDN_DECODE_BUFFERS(W), \
      device bfloat *table [[buffer(9)]], device float *sums [[buffer(10)]], \
      constant GDNDecodeBatchParams &params [[buffer(11)]], \
      constant ulong *state_tables [[buffer(12)]], GDN_DECODE_THREADS) { \
    GDN_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State) \
  }
// Each entry over an fp32 state and, as Name_bf16_state, a bf16 one, of the
// narrow rows (SPLASH_GDN_NARROW_ROWS) and, as ..._r16, of a verify block's.
#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, W, float) \
  GDN_DECODE_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, W, \
                    bfloat) \
  GDN_DECODE_KERNEL(Name##_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_TARGET_VERIFY_ROWS, W, \
                    float) \
  GDN_DECODE_KERNEL(Name##_bf16_state_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                    SPLASH_TARGET_VERIFY_ROWS, W, bfloat)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, Layout, \
                          W, float) \
  GDN_DECODE_TABLE_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                          SPLASH_GDN_NARROW_ROWS, Layout, W, bfloat) \
  GDN_DECODE_TABLE_KERNEL(Name##_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_TARGET_VERIFY_ROWS, \
                          Layout, W, float) \
  GDN_DECODE_TABLE_KERNEL(Name##_bf16_state_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                          SPLASH_TARGET_VERIFY_ROWS, Layout, W, bfloat)

// Four rows overlap reductions and arithmetic for higher memory-level parallelism.
GDN_DECODE_ENTRY(verify_gdn_fused, 16, 48, 128, 10240, 16640, bfloat)
GDN_DECODE_ENTRY(verify_gdn_fused_vh32, 16, 32, 128, 8192, 12544, bfloat)
// Table16 feeds the register tile, after norms that are F32 (a GGUF's) or bf16 (an MLX target's).
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16, 16, 48, 128, 10240, 16640, gguf_sg::Table16, bfloat)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16_vh32, 16, 32, 128, 8192, 12544, gguf_sg::Table16, bfloat)
GDN_DECODE_ENTRY(verify_gdn_fused_f32, 16, 48, 128, 10240, 16640, float)
GDN_DECODE_ENTRY(verify_gdn_fused_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16_f32, 16, 48, 128, 10240, 16640, gguf_sg::Table16, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16_vh32_f32, 16, 32, 128, 8192, 12544, gguf_sg::Table16, float)
// Qwen3.5-122B-A10B (64 value heads).
GDN_DECODE_ENTRY(verify_gdn_fused_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_DECODE_ENTRY(verify_gdn_fused_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16_vh64, 16, 64, 128, 12288, 20736, gguf_sg::Table16, bfloat)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16_vh64_f32, 16, 64, 128, 12288, 20736, gguf_sg::Table16, float)
// Qwen3.8-Flash-Next (16512-column rows), whose norms load as F32 from its
// GGUFs and its MLX images (model/SafetensorsImage.hpp float32Norms).
GDN_DECODE_ENTRY(verify_gdn_fused_p16512_f32, 16, 48, 128, 10240, 16512, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16_p16512_f32, 16, 48, 128, 10240, 16512, gguf_sg::Table16, float)

// The fold of a step's rows alone (GDN::addFold), over an fp32 state and, as
// Name_bf16_state, a bf16 one. It reads no packed rows, so shapes of one head
// layout share it.
#define GDN_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact) \
  kernel void Name(device const uchar *state [[buffer(0)]], device uchar *fold [[buffer(1)]], \
      device uchar *tape [[buffer(2)]], device const uint *retained_rows [[buffer(3)]], \
      constant GDNFoldParams &params [[buffer(4)]], GDN_DECODE_THREADS) { \
    threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> pending; \
    gdn_fold_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, 4, State, Exact>( \
        state, fold, tape, retained_rows, params, group, lane, simd_group, pending); \
  }
#define GDN_FOLD_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, Exact) \
  GDN_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, float, Exact) \
  GDN_FOLD_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, bfloat, Exact)

GDN_FOLD_ENTRY(verify_gdn_fold, 16, 48, 128, 10240, false)
GDN_FOLD_ENTRY(verify_gdn_fold_vh32, 16, 32, 128, 8192, false)
GDN_FOLD_ENTRY(verify_gdn_fold_vh64, 16, 64, 128, 12288, false)
// A cached state in the running format (--cached-states exact).
GDN_FOLD_ENTRY(verify_gdn_fold_exact, 16, 48, 128, 10240, true)
GDN_FOLD_ENTRY(verify_gdn_fold_exact_vh32, 16, 32, 128, 8192, true)
GDN_FOLD_ENTRY(verify_gdn_fold_exact_vh64, 16, 64, 128, 12288, true)
#undef GDN_FOLD_ENTRY
#undef GDN_FOLD_KERNEL
#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
