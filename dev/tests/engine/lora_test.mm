// Standalone Metal numerical parity + microbench test for ops::Lora
// (kernels/shared/lora.metal, ops/Lora.cpp, abi/Lora.h).
//
// Compile directly:
//   xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
//     -mmacosx-version-min=26.4 -fobjc-arc -Iruntime -Idev \
//     dev/tests/engine/lora_test.mm build/engine/libsplash.a \
//     -framework Foundation -framework Metal -framework IOKit -framework IOSurface \
//     -o build/engine-tests/lora-test
//
// Run:
//   MTL_SHADER_VALIDATION=1 build/engine-tests/lora-test build/splash.metallib

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Lora.h"
#include "ops/Lora.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::Lora;
using splash::ops::LoraAdapter;
using splash::ops::LoraBatchEntry;
using splash::ops::LoraDtype;

int gFailures = 0;

uint16_t floatToBf16(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

float bf16ToFloat(uint16_t v) {
  const uint32_t bits = static_cast<uint32_t>(v) << 16;
  float out = 0.0F;
  std::memcpy(&out, &bits, 4);
  return out;
}

std::vector<float> randomNormals(std::mt19937 &rng, size_t n, float stddev) {
  std::normal_distribution<float> dist(0.0F, stddev);
  std::vector<float> out(n);
  for (float &v : out) v = dist(rng);
  return out;
}

std::vector<uint16_t> toBf16(const std::vector<float> &vals) {
  std::vector<uint16_t> out(vals.size());
  std::transform(vals.begin(), vals.end(), out.begin(), floatToBf16);
  return out;
}

template <typename T>
MetalBuffer uploadShared(MetalBackend &backend, const std::vector<T> &vals) {
  MetalBuffer buf = backend.allocateBuffer(std::max<uint64_t>(vals.size() * sizeof(T), 16), BufferStorage::Shared,
                                           "lora-test");
  if (!vals.empty()) std::memcpy(buf.contents(), vals.data(), vals.size() * sizeof(T));
  return buf;
}

template <typename T>
std::vector<T> downloadShared(const MetalBuffer &buf, size_t count) {
  std::vector<T> out(count);
  std::memcpy(out.data(), buf.contents(), count * sizeof(T));
  return out;
}

// Prepares A [rank, K] and B (non-transposed [N, rank] and transposed [rank, N])
// along with exact FP64 CPU reference arrays.
struct TestWeights final {
  MetalBuffer aBuf;
  MetalBuffer bBuf;
  MetalBuffer bTransBuf;
  std::vector<double> aRef;
  std::vector<double> bRef; // [N, rank]
};

TestWeights makeWeights(MetalBackend &backend, std::mt19937 &rng, uint32_t K, uint32_t N, uint32_t rank,
                        LoraDtype dtype) {
  const std::vector<float> aFloat = randomNormals(rng, size_t(rank) * K, 0.03F);
  const std::vector<float> bFloat = randomNormals(rng, size_t(N) * rank, 0.03F);

  TestWeights w;
  w.aRef.resize(aFloat.size());
  w.bRef.resize(bFloat.size());

  if (dtype == LoraDtype::BFloat16) {
    std::vector<uint16_t> aBf = toBf16(aFloat);
    std::vector<uint16_t> bBf = toBf16(bFloat);
    std::vector<uint16_t> bTBf(bBf.size());
    for (size_t i = 0; i < aBf.size(); ++i) w.aRef[i] = bf16ToFloat(aBf[i]);
    for (uint32_t col = 0; col < N; ++col) {
      for (uint32_t r = 0; r < rank; ++r) {
        const uint16_t val = bBf[size_t(col) * rank + r];
        w.bRef[size_t(col) * rank + r] = bf16ToFloat(val);
        bTBf[size_t(r) * N + col] = val;
      }
    }
    w.aBuf = uploadShared(backend, aBf);
    w.bBuf = uploadShared(backend, bBf);
    w.bTransBuf = uploadShared(backend, bTBf);
  } else if (dtype == LoraDtype::Float16) {
    std::vector<uint16_t> aF16(aFloat.size()), bF16(bFloat.size()), bTF16(bFloat.size());
    for (size_t i = 0; i < aFloat.size(); ++i) {
      const __fp16 h = static_cast<__fp16>(aFloat[i]);
      w.aRef[i] = static_cast<double>(h);
      std::memcpy(&aF16[i], &h, 2);
    }
    for (uint32_t col = 0; col < N; ++col) {
      for (uint32_t r = 0; r < rank; ++r) {
        const __fp16 h = static_cast<__fp16>(bFloat[size_t(col) * rank + r]);
        w.bRef[size_t(col) * rank + r] = static_cast<double>(h);
        std::memcpy(&bF16[size_t(col) * rank + r], &h, 2);
        std::memcpy(&bTF16[size_t(r) * N + col], &h, 2);
      }
    }
    w.aBuf = uploadShared(backend, aF16);
    w.bBuf = uploadShared(backend, bF16);
    w.bTransBuf = uploadShared(backend, bTF16);
  } else {
    std::vector<float> bTF32(bFloat.size());
    for (size_t i = 0; i < aFloat.size(); ++i) w.aRef[i] = aFloat[i];
    for (uint32_t col = 0; col < N; ++col) {
      for (uint32_t r = 0; r < rank; ++r) {
        const float val = bFloat[size_t(col) * rank + r];
        w.bRef[size_t(col) * rank + r] = val;
        bTF32[size_t(r) * N + col] = val;
      }
    }
    w.aBuf = uploadShared(backend, aFloat);
    w.bBuf = uploadShared(backend, bFloat);
    w.bTransBuf = uploadShared(backend, bTF32);
  }
  return w;
}

// Computes exact FP64 CPU reference for one LoRA slice accumulated into `yRef`:
// yRef[row, outOffset : outOffset + N] += scale * ((X[row, 0:K] @ A^T) @ B^T)
void accumulateCpuReference(const std::vector<uint16_t> &xBf,
                            uint32_t rows,
                            uint32_t K,
                            uint32_t inputStride,
                            const std::vector<double> &aRef,
                            const std::vector<double> &bRef,
                            uint32_t N,
                            uint32_t rank,
                            float scale,
                            std::vector<double> &yRef,
                            uint32_t outputStride,
                            uint32_t outputOffset) {
  std::vector<double> hidden(size_t(rows) * rank, 0.0);
  for (uint32_t row = 0; row < rows; ++row) {
    const uint16_t *xRow = xBf.data() + size_t(row) * inputStride;
    for (uint32_t r = 0; r < rank; ++r) {
      const double *aRow = aRef.data() + size_t(r) * K;
      double sum = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        sum += static_cast<double>(bf16ToFloat(xRow[k])) * aRow[k];
      }
      hidden[size_t(row) * rank + r] = sum;
    }
  }
  for (uint32_t row = 0; row < rows; ++row) {
    const double *hRow = hidden.data() + size_t(row) * rank;
    double *yRow = yRef.data() + size_t(row) * outputStride + outputOffset;
    for (uint32_t col = 0; col < N; ++col) {
      const double *bRow = bRef.data() + size_t(col) * rank;
      double acc = 0.0;
      for (uint32_t r = 0; r < rank; ++r) acc += hRow[r] * bRow[r];
      yRow[col] += static_cast<double>(scale) * acc;
    }
  }
}

struct ParityStats final {
  double maxAbsErr = 0.0;
  bool slicePreserved = true;
};

ParityStats compareOutput(const std::vector<uint16_t> &gotBf,
                          const std::vector<uint16_t> &yInitBf,
                          const std::vector<double> &yRef,
                          uint32_t rows,
                          uint32_t outputStride,
                          const std::vector<std::pair<uint32_t, uint32_t>> &activeRanges) {
  ParityStats stats;
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t c = 0; c < outputStride; ++c) {
      const size_t idx = size_t(row) * outputStride + c;
      bool inActive = false;
      for (const auto &[off, width] : activeRanges) {
        if (c >= off && c < off + width) {
          inActive = true;
          break;
        }
      }
      if (!inActive) {
        if (gotBf[idx] != yInitBf[idx]) stats.slicePreserved = false;
      } else {
        const double err = std::fabs(static_cast<double>(bf16ToFloat(gotBf[idx])) - yRef[idx]);
        stats.maxAbsErr = std::max(stats.maxAbsErr, err);
      }
    }
  }
  return stats;
}

const char *dtypeName(LoraDtype dtype) {
  switch (dtype) {
  case LoraDtype::BFloat16: return "bf16";
  case LoraDtype::Float16: return "f16";
  case LoraDtype::Float32: return "f32";
  }
  return "?";
}

void checkSingleParity(MetalBackend &backend,
                       std::mt19937 &rng,
                       uint32_t rows,
                       uint32_t K,
                       uint32_t N,
                       uint32_t rank,
                       LoraDtype dtype,
                       bool bTransposed,
                       uint32_t inputStride,
                       uint32_t outputStride,
                       uint32_t outputOffset) {
  constexpr float kScale = 2.0F;
  const std::vector<uint16_t> xBf = toBf16(randomNormals(rng, size_t(rows) * inputStride, 0.25F));
  const std::vector<uint16_t> yInitBf = toBf16(randomNormals(rng, size_t(rows) * outputStride, 0.25F));
  const TestWeights w = makeWeights(backend, rng, K, N, rank, dtype);

  std::vector<double> yRef(yInitBf.size());
  for (size_t i = 0; i < yInitBf.size(); ++i) yRef[i] = bf16ToFloat(yInitBf[i]);
  accumulateCpuReference(xBf, rows, K, inputStride, w.aRef, w.bRef, N, rank, kScale, yRef, outputStride, outputOffset);

  const MetalBuffer xBuf = uploadShared(backend, xBf);
  const MetalBuffer outBuf = uploadShared(backend, yInitBf);
  const MetalBuffer scBuf =
      backend.allocateBuffer(std::max<uint64_t>(uint64_t(rows) * rank * sizeof(float), 16), BufferStorage::Shared,
                             "lora-scratch");
  const LoraAdapter adapter{w.aBuf, bTransposed ? w.bTransBuf : w.bBuf, K, N, rank, kScale, dtype, bTransposed};

  CommandGraph graph;
  Lora::add(graph, xBuf, outBuf, scBuf, adapter, rows, inputStride, outputStride, outputOffset);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const std::vector<uint16_t> gotBf = downloadShared<uint16_t>(outBuf, yInitBf.size());
  const ParityStats stats = compareOutput(gotBf, yInitBf, yRef, rows, outputStride, {{outputOffset, N}});
  const bool ok = stats.slicePreserved && stats.maxAbsErr < 1e-2;
  if (!ok) ++gFailures;
  std::printf("parity single %-4s %-3s rows=%4u K=%4u N=%4u r=%2u off=%4u: max_abs_err=%.6e slice_ok=%d [%s]\n",
              dtypeName(dtype), bTransposed ? "B_T" : "B", rows, K, N, rank, outputOffset, stats.maxAbsErr,
              stats.slicePreserved ? 1 : 0, ok ? "OK" : "FAIL");
}

void checkBatchParity(MetalBackend &backend,
                      std::mt19937 &rng,
                      uint32_t rows,
                      uint32_t K,
                      LoraDtype dtype,
                      bool bTransposed) {
  constexpr float kScale = 2.0F;
  constexpr uint32_t qN = 4096, kN = 512, vN = 512, rank = 32;
  constexpr uint32_t stride = qN + kN + vN; // 5120
  const std::vector<uint16_t> xBf = toBf16(randomNormals(rng, size_t(rows) * K, 0.25F));
  const std::vector<uint16_t> yInitBf = toBf16(randomNormals(rng, size_t(rows) * stride, 0.25F));

  const TestWeights wq = makeWeights(backend, rng, K, qN, rank, dtype);
  const TestWeights wk = makeWeights(backend, rng, K, kN, rank, dtype);
  const TestWeights wv = makeWeights(backend, rng, K, vN, rank, dtype);

  std::vector<double> yRef(yInitBf.size());
  for (size_t i = 0; i < yInitBf.size(); ++i) yRef[i] = bf16ToFloat(yInitBf[i]);
  accumulateCpuReference(xBf, rows, K, K, wq.aRef, wq.bRef, qN, rank, kScale, yRef, stride, 0);
  accumulateCpuReference(xBf, rows, K, K, wk.aRef, wk.bRef, kN, rank, kScale, yRef, stride, qN);
  accumulateCpuReference(xBf, rows, K, K, wv.aRef, wv.bRef, vN, rank, kScale, yRef, stride, qN + kN);

  const MetalBuffer xBuf = uploadShared(backend, xBf);
  const MetalBuffer outBuf = uploadShared(backend, yInitBf);
  const MetalBuffer scBuf =
      backend.allocateBuffer(uint64_t(rows) * (rank * 3u) * sizeof(float), BufferStorage::Shared, "lora-batch-scratch");

  const LoraAdapter aq{wq.aBuf, bTransposed ? wq.bTransBuf : wq.bBuf, K, qN, rank, kScale, dtype, bTransposed};
  const LoraAdapter ak{wk.aBuf, bTransposed ? wk.bTransBuf : wk.bBuf, K, kN, rank, kScale, dtype, bTransposed};
  const LoraAdapter av{wv.aBuf, bTransposed ? wv.bTransBuf : wv.bBuf, K, vN, rank, kScale, dtype, bTransposed};
  const std::array<LoraBatchEntry, 3> entries{{{&aq, 0u}, {&ak, qN}, {&av, qN + kN}}};

  CommandGraph graph;
  Lora::addBatch(graph, xBuf, outBuf, scBuf, entries, rows, K, stride);
  if (graph.dispatches().size() != 2u) {
    ++gFailures;
    std::printf("batch dispatch count expected 2, got %zu [FAIL]\n", graph.dispatches().size());
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  const std::vector<uint16_t> gotBf = downloadShared<uint16_t>(outBuf, yInitBf.size());
  const ParityStats stats =
      compareOutput(gotBf, yInitBf, yRef, rows, stride, {{0u, qN}, {qN, kN}, {qN + kN, vN}});
  const bool ok = stats.slicePreserved && stats.maxAbsErr < 1e-2;
  if (!ok) ++gFailures;
  std::printf("parity batch  %-4s %-3s rows=%4u K=%4u N=4096+512+512 r=32: max_abs_err=%.6e [dispatches=%zu] [%s]\n",
              dtypeName(dtype), bTransposed ? "B_T" : "B", rows, K, stats.maxAbsErr, graph.dispatches().size(),
              ok ? "OK" : "FAIL");
}

// ---------------------------------------------------------------------------
// Old scalar baseline compiled directly from source via MTLDevice for A/B timing
// ---------------------------------------------------------------------------
static NSString *const kOldScalarMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct LoraParams {
  uint rows;
  uint input_width;
  uint output_width;
  uint rank;
  uint input_stride;
  uint output_stride;
  uint output_offset;
  float scale;
};

constant constexpr uint kLoraProjectAThreads = 128;
constant constexpr uint kLoraProjectASimdgroups = kLoraProjectAThreads / 32;

template <typename WeightT>
inline void old_project_a_impl(device const bfloat *input,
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
inline void old_add_b_impl(device const float *hidden,
                           device const WeightT *b,
                           device bfloat *output,
                           constant LoraParams &p,
                           uint2 group,
                           uint tid,
                           threadgroup float *h) {
  const uint row = group.y;
  if (row >= p.rows) return;
  if (tid < p.rank) h[tid] = hidden[ulong(row) * p.rank + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint col = group.x * 256u + tid;
  if (col >= p.output_width) return;
  device const WeightT *w = b + ulong(col) * p.rank;
  float acc = 0.0f;
  for (uint r = 0; r < p.rank; ++r) acc += h[r] * float(w[r]);
  const ulong out_idx = ulong(row) * p.output_stride + p.output_offset + col;
  output[out_idx] = bfloat(float(output[out_idx]) + p.scale * acc);
}

#define OLD_LORA_KERNELS(Suffix, WeightT)                                      \
  kernel void old_lora_project_a_##Suffix(                                     \
      device const bfloat *input [[buffer(0)]],                                \
      device const WeightT *a [[buffer(1)]],                                   \
      device float *hidden [[buffer(2)]],                                      \
      constant LoraParams &p [[buffer(3)]],                                    \
      uint2 group [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup float partials[kLoraProjectASimdgroups];                       \
    old_project_a_impl(input, a, hidden, p, group, tid, lane, sg, partials);   \
  }                                                                            \
  kernel void old_lora_add_b_##Suffix(                                         \
      device const float *hidden [[buffer(0)]],                                \
      device const WeightT *b [[buffer(1)]],                                   \
      device bfloat *output [[buffer(2)]],                                     \
      constant LoraParams &p [[buffer(3)]],                                    \
      uint2 group [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]]) {                              \
    threadgroup float h[64];                                                   \
    old_add_b_impl(hidden, b, output, p, group, tid, h);                       \
  }

OLD_LORA_KERNELS(bf16, bfloat)
OLD_LORA_KERNELS(f32, float)
)";

double medianOf(std::vector<double> &v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct BenchBuffers final {
  MetalBuffer input;
  MetalBuffer aq, ak, av;
  MetalBuffer bq, bk, bv;
  MetalBuffer scratch;
  MetalBuffer output;
};

BenchBuffers makeBenchBuffers(MetalBackend &backend, uint32_t maxRows, uint32_t K, uint32_t rank, LoraDtype dtype) {
  const uint64_t elemBytes = dtype == LoraDtype::Float32 ? 4 : 2;
  constexpr uint32_t maxN = 4096, kvN = 512, maxStride = 5120;
  return {
      backend.allocateBuffer(uint64_t(maxRows) * K * 2, BufferStorage::Private, "bench-x"),
      backend.allocateBuffer(uint64_t(rank) * K * elemBytes, BufferStorage::Private, "bench-aq"),
      backend.allocateBuffer(uint64_t(rank) * K * elemBytes, BufferStorage::Private, "bench-ak"),
      backend.allocateBuffer(uint64_t(rank) * K * elemBytes, BufferStorage::Private, "bench-av"),
      backend.allocateBuffer(uint64_t(maxN) * rank * elemBytes, BufferStorage::Private, "bench-bq"),
      backend.allocateBuffer(uint64_t(kvN) * rank * elemBytes, BufferStorage::Private, "bench-bk"),
      backend.allocateBuffer(uint64_t(kvN) * rank * elemBytes, BufferStorage::Private, "bench-bv"),
      backend.allocateBuffer(uint64_t(maxRows) * (rank * 3u) * 4, BufferStorage::Private, "bench-sc"),
      backend.allocateBuffer(uint64_t(maxRows) * maxStride * 2, BufferStorage::Private, "bench-out"),
  };
}

class OldScalarRunner final {
public:
  OldScalarRunner() {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) throw std::runtime_error("no Metal device");
    queue_ = [device_ newCommandQueue];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [device_ newLibraryWithSource:kOldScalarMetalSource options:opts error:&err];
    if (!lib) {
      throw std::runtime_error(std::string("old scalar compile failed: ") +
                               (err ? err.localizedDescription.UTF8String : "unknown"));
    }
    auto makePso = [&](NSString *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:name];
      if (!fn) throw std::runtime_error("missing old scalar fn");
      NSError *psoErr = nil;
      id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&psoErr];
      if (!pso) throw std::runtime_error("old scalar PSO failed");
      return pso;
    };
    projABf16_ = makePso(@"old_lora_project_a_bf16");
    addBBf16_ = makePso(@"old_lora_add_b_bf16");
    projAF32_ = makePso(@"old_lora_project_a_f32");
    addBF32_ = makePso(@"old_lora_add_b_f32");
    input_ = [device_ newBufferWithLength:uint64_t(2048) * 2048 * 2 options:MTLResourceStorageModePrivate];
    a_ = [device_ newBufferWithLength:uint64_t(32) * 2048 * 4 options:MTLResourceStorageModePrivate];
    b_ = [device_ newBufferWithLength:uint64_t(4096) * 32 * 4 options:MTLResourceStorageModePrivate];
    scratch_ = [device_ newBufferWithLength:uint64_t(2048) * 32 * 4 options:MTLResourceStorageModePrivate];
    output_ = [device_ newBufferWithLength:uint64_t(2048) * 4096 * 2 options:MTLResourceStorageModePrivate];
  }

  double runOnce(uint32_t rows, uint32_t K, uint32_t N, uint32_t rank, LoraDtype dtype, uint32_t repeats) {
    const LoraParams params{rows, K, N, rank, K, N, 0u, 2.0F};
    id<MTLComputePipelineState> projPso = dtype == LoraDtype::Float32 ? projAF32_ : projABf16_;
    id<MTLComputePipelineState> addPso = dtype == LoraDtype::Float32 ? addBF32_ : addBBf16_;
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (uint32_t i = 0; i < repeats; ++i) {
      [enc setComputePipelineState:projPso];
      [enc setBuffer:input_ offset:0 atIndex:0];
      [enc setBuffer:a_ offset:0 atIndex:1];
      [enc setBuffer:scratch_ offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(rank, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:addPso];
      [enc setBuffer:scratch_ offset:0 atIndex:0];
      [enc setBuffer:b_ offset:0 atIndex:1];
      [enc setBuffer:output_ offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / repeats;
  }

private:
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLComputePipelineState> projABf16_ = nil;
  id<MTLComputePipelineState> addBBf16_ = nil;
  id<MTLComputePipelineState> projAF32_ = nil;
  id<MTLComputePipelineState> addBF32_ = nil;
  id<MTLBuffer> input_ = nil;
  id<MTLBuffer> a_ = nil;
  id<MTLBuffer> b_ = nil;
  id<MTLBuffer> scratch_ = nil;
  id<MTLBuffer> output_ = nil;
};

double runNewOnce(MetalBackend &backend,
                  const BenchBuffers &buf,
                  uint32_t rows,
                  uint32_t K,
                  uint32_t N,
                  uint32_t rank,
                  LoraDtype dtype,
                  bool bTransposed,
                  uint32_t repeats) {
  const LoraAdapter adapter{buf.aq, buf.bq, K, N, rank, 2.0F, dtype, bTransposed};
  CommandGraph graph;
  for (uint32_t i = 0; i < repeats; ++i) {
    Lora::add(graph, buf.input, buf.output, buf.scratch, adapter, rows, K, N, 0u);
  }
  return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e3 / repeats;
}

double runBatchQkvOnce(MetalBackend &backend,
                       const BenchBuffers &buf,
                       uint32_t rows,
                       uint32_t K,
                       uint32_t rank,
                       LoraDtype dtype,
                       bool bTransposed,
                       bool fusedBatch,
                       uint32_t repeats) {
  constexpr uint32_t qN = 4096, kN = 512, vN = 512, stride = 5120;
  const LoraAdapter aq{buf.aq, buf.bq, K, qN, rank, 2.0F, dtype, bTransposed};
  const LoraAdapter ak{buf.ak, buf.bk, K, kN, rank, 2.0F, dtype, bTransposed};
  const LoraAdapter av{buf.av, buf.bv, K, vN, rank, 2.0F, dtype, bTransposed};
  const std::array<LoraBatchEntry, 3> entries{{{&aq, 0u}, {&ak, qN}, {&av, qN + kN}}};

  CommandGraph graph;
  for (uint32_t i = 0; i < repeats; ++i) {
    if (fusedBatch) {
      Lora::addBatch(graph, buf.input, buf.output, buf.scratch, entries, rows, K, stride);
    } else {
      Lora::add(graph, buf.input, buf.output, buf.scratch, aq, rows, K, stride, 0u);
      Lora::add(graph, buf.input, buf.output, buf.scratch, ak, rows, K, stride, qN);
      Lora::add(graph, buf.input, buf.output, buf.scratch, av, rows, K, stride, qN + kN);
    }
  }
  return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e3 / repeats;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 2) {
        std::cerr << "usage: lora-test <metallib>\n";
        return 2;
      }
      MetalBackend backend(argv[1]);
      OldScalarRunner oldRunner;
      std::mt19937 rng(42);

      std::printf("=== LoRA Parity Tests (vs CPU FP64, max_abs_err < 1e-2) ===\n");
      for (const LoraDtype dtype : {LoraDtype::Float32, LoraDtype::BFloat16}) {
        for (const bool bTransposed : {false, true}) {
          for (const uint32_t N : {4096u, 512u}) {
            for (const uint32_t rows : {1u, 8u, 16u, 48u, 80u, 2048u}) {
              checkSingleParity(backend, rng, rows, 2048u, N, 32u, dtype, bTransposed, 2048u, N, 0u);
            }
          }
        }
      }

      // Edge-case parity: f16, non-aligned widths/strides/offsets, odd rank & rows.
      checkSingleParity(backend, rng, 7u, 517u, 515u, 13u, LoraDtype::Float16, false, 521u, 530u, 3u);
      checkSingleParity(backend, rng, 19u, 517u, 515u, 13u, LoraDtype::Float16, true, 521u, 530u, 3u);
      checkSingleParity(backend, rng, 33u, 512u, 768u, 64u, LoraDtype::Float32, false, 512u, 1536u, 512u);
      checkSingleParity(backend, rng, 33u, 512u, 768u, 64u, LoraDtype::Float32, true, 512u, 1536u, 512u);
      checkSingleParity(backend, rng, 5u, 13u, 19u, 1u, LoraDtype::BFloat16, false, 13u, 32u, 5u);
      checkSingleParity(backend, rng, 5u, 13u, 19u, 1u, LoraDtype::BFloat16, true, 13u, 32u, 5u);

      // Batch Q+K+V parity tests.
      for (const LoraDtype dtype : {LoraDtype::Float32, LoraDtype::BFloat16}) {
        for (const bool bTransposed : {false, true}) {
          for (const uint32_t rows : {1u, 8u, 16u, 48u, 80u, 2048u}) {
            checkBatchParity(backend, rng, rows, 2048u, dtype, bTransposed);
          }
        }
      }

      if (gFailures != 0) {
        std::printf("FAILED %d parity checks\n", gFailures);
        return 1;
      }

      std::printf("\n=== LoRA Kernel Microbench (median kernel ms, interleaved ABBA, 9 rounds) ===\n");
      std::printf("%-5s %-4s %-4s | %9s %9s %9s | %7s %7s\n",
                  "dtype", "rows", "N", "old_ms", "new_B_ms", "new_BT_ms", "spd_B", "spd_BT");
      for (const LoraDtype dtype : {LoraDtype::Float32, LoraDtype::BFloat16}) {
        const BenchBuffers buf = makeBenchBuffers(backend, 2048u, 2048u, 32u, dtype);
        for (const uint32_t N : {4096u, 512u}) {
          for (const uint32_t rows : {1u, 8u, 16u, 48u, 80u, 2048u}) {
            const uint32_t repeats = rows >= 2048u ? 16u : (rows >= 48u ? 64u : 256u);
            constexpr uint32_t kRounds = 9u;
            for (uint32_t w = 0; w < 3; ++w) {
              static_cast<void>(oldRunner.runOnce(rows, 2048u, N, 32u, dtype, repeats));
              static_cast<void>(runNewOnce(backend, buf, rows, 2048u, N, 32u, dtype, false, repeats));
              static_cast<void>(runNewOnce(backend, buf, rows, 2048u, N, 32u, dtype, true, repeats));
            }
            std::vector<double> oldS, newBS, newBTS;
            for (uint32_t r = 0; r < kRounds; ++r) {
              if (r % 2 == 0) {
                oldS.push_back(oldRunner.runOnce(rows, 2048u, N, 32u, dtype, repeats));
                newBS.push_back(runNewOnce(backend, buf, rows, 2048u, N, 32u, dtype, false, repeats));
                newBTS.push_back(runNewOnce(backend, buf, rows, 2048u, N, 32u, dtype, true, repeats));
              } else {
                newBTS.push_back(runNewOnce(backend, buf, rows, 2048u, N, 32u, dtype, true, repeats));
                newBS.push_back(runNewOnce(backend, buf, rows, 2048u, N, 32u, dtype, false, repeats));
                oldS.push_back(oldRunner.runOnce(rows, 2048u, N, 32u, dtype, repeats));
              }
            }
            const double oldMs = medianOf(oldS);
            const double newBMs = medianOf(newBS);
            const double newBTMs = medianOf(newBTS);
            std::printf("%-5s %4u %4u | %9.4f %9.4f %9.4f | %6.2fx %6.2fx\n",
                        dtypeName(dtype), rows, N, oldMs, newBMs, newBTMs, oldMs / newBMs, oldMs / newBTMs);
          }
        }
      }

      std::printf("\n=== LoRA Q+K+V (4096+512+512, K=2048, r=32) 3xLora::add vs Lora::addBatch ===\n");
      std::printf("%-5s %-4s %-3s | %9s %9s | %7s\n",
                  "dtype", "rows", "B", "3x_add_ms", "batch_ms", "speedup");
      for (const LoraDtype dtype : {LoraDtype::Float32, LoraDtype::BFloat16}) {
        const BenchBuffers buf = makeBenchBuffers(backend, 2048u, 2048u, 32u, dtype);
        for (const bool bTransposed : {false, true}) {
          for (const uint32_t rows : {1u, 8u, 16u, 48u, 80u, 2048u}) {
            const uint32_t repeats = rows >= 2048u ? 16u : (rows >= 48u ? 64u : 256u);
            constexpr uint32_t kRounds = 9u;
            for (uint32_t w = 0; w < 3; ++w) {
              static_cast<void>(runBatchQkvOnce(backend, buf, rows, 2048u, 32u, dtype, bTransposed, false, repeats));
              static_cast<void>(runBatchQkvOnce(backend, buf, rows, 2048u, 32u, dtype, bTransposed, true, repeats));
            }
            std::vector<double> seqS, batS;
            for (uint32_t r = 0; r < kRounds; ++r) {
              if (r % 2 == 0) {
                seqS.push_back(runBatchQkvOnce(backend, buf, rows, 2048u, 32u, dtype, bTransposed, false, repeats));
                batS.push_back(runBatchQkvOnce(backend, buf, rows, 2048u, 32u, dtype, bTransposed, true, repeats));
              } else {
                batS.push_back(runBatchQkvOnce(backend, buf, rows, 2048u, 32u, dtype, bTransposed, true, repeats));
                seqS.push_back(runBatchQkvOnce(backend, buf, rows, 2048u, 32u, dtype, bTransposed, false, repeats));
              }
            }
            const double seqMs = medianOf(seqS);
            const double batMs = medianOf(batS);
            std::printf("%-5s %4u %-3s | %9.4f %9.4f | %6.2fx\n",
                        dtypeName(dtype), rows, bTransposed ? "B_T" : "B", seqMs, batMs, seqMs / batMs);
          }
        }
      }

      std::printf("\nALL TESTS PASSED\n");
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "fatal: " << e.what() << '\n';
      return 1;
    }
  }
}
