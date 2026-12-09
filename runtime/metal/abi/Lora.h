#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LORA_MAXIMUM_RANK 64u
#define LORA_MAXIMUM_BATCH 3u
#define LORA_DTYPE_BF16 0u
#define LORA_DTYPE_F16 1u
#define LORA_DTYPE_F32 2u

// `rows` rows of `rank`-rank LoRA accumulation into `output`:
// output[row, output_offset : output_offset + output_width] +=
//     scale * ((input[row, 0 : input_width] @ A^T) @ B^T)
// where A is [rank, input_width] and B is [output_width, rank]
// (or [rank, output_width] for transposed-B kernels).
struct LoraParams {
  uint32_t rows;
  uint32_t input_width;
  uint32_t output_width;
  uint32_t rank;
  uint32_t input_stride;
  uint32_t output_stride;
  uint32_t output_offset;
  float scale;
};

static_assert(sizeof(LoraParams) == 32,
              "LoRA parameters are 32 bytes on both sides");

struct LoraBatchSlice {
  uint32_t output_width;
  uint32_t rank;
  uint32_t rank_offset;
  uint32_t output_offset;
  float scale;
  uint32_t reserved;
};

static_assert(sizeof(LoraBatchSlice) == 24,
              "LoRA batch slice is 24 bytes on both sides");

struct LoraBatchParams {
  uint32_t rows;
  uint32_t input_width;
  uint32_t input_stride;
  uint32_t output_stride;
  uint32_t total_rank;
  uint32_t count;
  uint32_t reserved0;
  uint32_t reserved1;
  struct LoraBatchSlice slices[LORA_MAXIMUM_BATCH];
};

static_assert(sizeof(LoraBatchParams) == 104,
              "LoRA batch parameters are 104 bytes on both sides");
