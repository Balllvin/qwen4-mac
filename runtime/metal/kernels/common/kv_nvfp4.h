#pragma once

#include <metal_stdlib>

using namespace metal;

// Native NVFP4 (E2M1 + per-16-element FP8 E4M3 scale) KV cache format for
// Qwen4-35B-A3B QSA layers, matching vLLM's qsa_nvfp4._store_qat_row bit-for-bit.
struct SplashKvNvfp4 {};

constant uint SplashKvNvfp4Group = 16u;

constant float kSplashNvfp4E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Pre-scaled 256-entry byte -> half2(lo * 256, hi * 256) lookup table (1 KiB).
// Paired with splash_nvfp4_e4m3_to_half_scaled(s) == 2^-8 * E4M3(s), one FP16
// vector multiply yields exact E2M1 * E4M3 in a single ALU op.
constant half2 kSplashNvfp4PairX256[256] = {
    half2(0.0h, 0.0h), half2(128.0h, 0.0h), half2(256.0h, 0.0h), half2(384.0h, 0.0h),
    half2(512.0h, 0.0h), half2(768.0h, 0.0h), half2(1024.0h, 0.0h), half2(1536.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-128.0h, 0.0h), half2(-256.0h, 0.0h), half2(-384.0h, 0.0h),
    half2(-512.0h, 0.0h), half2(-768.0h, 0.0h), half2(-1024.0h, 0.0h), half2(-1536.0h, 0.0h),
    half2(0.0h, 128.0h), half2(128.0h, 128.0h), half2(256.0h, 128.0h), half2(384.0h, 128.0h),
    half2(512.0h, 128.0h), half2(768.0h, 128.0h), half2(1024.0h, 128.0h), half2(1536.0h, 128.0h),
    half2(-0.0h, 128.0h), half2(-128.0h, 128.0h), half2(-256.0h, 128.0h), half2(-384.0h, 128.0h),
    half2(-512.0h, 128.0h), half2(-768.0h, 128.0h), half2(-1024.0h, 128.0h), half2(-1536.0h, 128.0h),
    half2(0.0h, 256.0h), half2(128.0h, 256.0h), half2(256.0h, 256.0h), half2(384.0h, 256.0h),
    half2(512.0h, 256.0h), half2(768.0h, 256.0h), half2(1024.0h, 256.0h), half2(1536.0h, 256.0h),
    half2(-0.0h, 256.0h), half2(-128.0h, 256.0h), half2(-256.0h, 256.0h), half2(-384.0h, 256.0h),
    half2(-512.0h, 256.0h), half2(-768.0h, 256.0h), half2(-1024.0h, 256.0h), half2(-1536.0h, 256.0h),
    half2(0.0h, 384.0h), half2(128.0h, 384.0h), half2(256.0h, 384.0h), half2(384.0h, 384.0h),
    half2(512.0h, 384.0h), half2(768.0h, 384.0h), half2(1024.0h, 384.0h), half2(1536.0h, 384.0h),
    half2(-0.0h, 384.0h), half2(-128.0h, 384.0h), half2(-256.0h, 384.0h), half2(-384.0h, 384.0h),
    half2(-512.0h, 384.0h), half2(-768.0h, 384.0h), half2(-1024.0h, 384.0h), half2(-1536.0h, 384.0h),
    half2(0.0h, 512.0h), half2(128.0h, 512.0h), half2(256.0h, 512.0h), half2(384.0h, 512.0h),
    half2(512.0h, 512.0h), half2(768.0h, 512.0h), half2(1024.0h, 512.0h), half2(1536.0h, 512.0h),
    half2(-0.0h, 512.0h), half2(-128.0h, 512.0h), half2(-256.0h, 512.0h), half2(-384.0h, 512.0h),
    half2(-512.0h, 512.0h), half2(-768.0h, 512.0h), half2(-1024.0h, 512.0h), half2(-1536.0h, 512.0h),
    half2(0.0h, 768.0h), half2(128.0h, 768.0h), half2(256.0h, 768.0h), half2(384.0h, 768.0h),
    half2(512.0h, 768.0h), half2(768.0h, 768.0h), half2(1024.0h, 768.0h), half2(1536.0h, 768.0h),
    half2(-0.0h, 768.0h), half2(-128.0h, 768.0h), half2(-256.0h, 768.0h), half2(-384.0h, 768.0h),
    half2(-512.0h, 768.0h), half2(-768.0h, 768.0h), half2(-1024.0h, 768.0h), half2(-1536.0h, 768.0h),
    half2(0.0h, 1024.0h), half2(128.0h, 1024.0h), half2(256.0h, 1024.0h), half2(384.0h, 1024.0h),
    half2(512.0h, 1024.0h), half2(768.0h, 1024.0h), half2(1024.0h, 1024.0h), half2(1536.0h, 1024.0h),
    half2(-0.0h, 1024.0h), half2(-128.0h, 1024.0h), half2(-256.0h, 1024.0h), half2(-384.0h, 1024.0h),
    half2(-512.0h, 1024.0h), half2(-768.0h, 1024.0h), half2(-1024.0h, 1024.0h), half2(-1536.0h, 1024.0h),
    half2(0.0h, 1536.0h), half2(128.0h, 1536.0h), half2(256.0h, 1536.0h), half2(384.0h, 1536.0h),
    half2(512.0h, 1536.0h), half2(768.0h, 1536.0h), half2(1024.0h, 1536.0h), half2(1536.0h, 1536.0h),
    half2(-0.0h, 1536.0h), half2(-128.0h, 1536.0h), half2(-256.0h, 1536.0h), half2(-384.0h, 1536.0h),
    half2(-512.0h, 1536.0h), half2(-768.0h, 1536.0h), half2(-1024.0h, 1536.0h), half2(-1536.0h, 1536.0h),
    half2(0.0h, -0.0h), half2(128.0h, -0.0h), half2(256.0h, -0.0h), half2(384.0h, -0.0h),
    half2(512.0h, -0.0h), half2(768.0h, -0.0h), half2(1024.0h, -0.0h), half2(1536.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-128.0h, -0.0h), half2(-256.0h, -0.0h), half2(-384.0h, -0.0h),
    half2(-512.0h, -0.0h), half2(-768.0h, -0.0h), half2(-1024.0h, -0.0h), half2(-1536.0h, -0.0h),
    half2(0.0h, -128.0h), half2(128.0h, -128.0h), half2(256.0h, -128.0h), half2(384.0h, -128.0h),
    half2(512.0h, -128.0h), half2(768.0h, -128.0h), half2(1024.0h, -128.0h), half2(1536.0h, -128.0h),
    half2(-0.0h, -128.0h), half2(-128.0h, -128.0h), half2(-256.0h, -128.0h), half2(-384.0h, -128.0h),
    half2(-512.0h, -128.0h), half2(-768.0h, -128.0h), half2(-1024.0h, -128.0h), half2(-1536.0h, -128.0h),
    half2(0.0h, -256.0h), half2(128.0h, -256.0h), half2(256.0h, -256.0h), half2(384.0h, -256.0h),
    half2(512.0h, -256.0h), half2(768.0h, -256.0h), half2(1024.0h, -256.0h), half2(1536.0h, -256.0h),
    half2(-0.0h, -256.0h), half2(-128.0h, -256.0h), half2(-256.0h, -256.0h), half2(-384.0h, -256.0h),
    half2(-512.0h, -256.0h), half2(-768.0h, -256.0h), half2(-1024.0h, -256.0h), half2(-1536.0h, -256.0h),
    half2(0.0h, -384.0h), half2(128.0h, -384.0h), half2(256.0h, -384.0h), half2(384.0h, -384.0h),
    half2(512.0h, -384.0h), half2(768.0h, -384.0h), half2(1024.0h, -384.0h), half2(1536.0h, -384.0h),
    half2(-0.0h, -384.0h), half2(-128.0h, -384.0h), half2(-256.0h, -384.0h), half2(-384.0h, -384.0h),
    half2(-512.0h, -384.0h), half2(-768.0h, -384.0h), half2(-1024.0h, -384.0h), half2(-1536.0h, -384.0h),
    half2(0.0h, -512.0h), half2(128.0h, -512.0h), half2(256.0h, -512.0h), half2(384.0h, -512.0h),
    half2(512.0h, -512.0h), half2(768.0h, -512.0h), half2(1024.0h, -512.0h), half2(1536.0h, -512.0h),
    half2(-0.0h, -512.0h), half2(-128.0h, -512.0h), half2(-256.0h, -512.0h), half2(-384.0h, -512.0h),
    half2(-512.0h, -512.0h), half2(-768.0h, -512.0h), half2(-1024.0h, -512.0h), half2(-1536.0h, -512.0h),
    half2(0.0h, -768.0h), half2(128.0h, -768.0h), half2(256.0h, -768.0h), half2(384.0h, -768.0h),
    half2(512.0h, -768.0h), half2(768.0h, -768.0h), half2(1024.0h, -768.0h), half2(1536.0h, -768.0h),
    half2(-0.0h, -768.0h), half2(-128.0h, -768.0h), half2(-256.0h, -768.0h), half2(-384.0h, -768.0h),
    half2(-512.0h, -768.0h), half2(-768.0h, -768.0h), half2(-1024.0h, -768.0h), half2(-1536.0h, -768.0h),
    half2(0.0h, -1024.0h), half2(128.0h, -1024.0h), half2(256.0h, -1024.0h), half2(384.0h, -1024.0h),
    half2(512.0h, -1024.0h), half2(768.0h, -1024.0h), half2(1024.0h, -1024.0h), half2(1536.0h, -1024.0h),
    half2(-0.0h, -1024.0h), half2(-128.0h, -1024.0h), half2(-256.0h, -1024.0h), half2(-384.0h, -1024.0h),
    half2(-512.0h, -1024.0h), half2(-768.0h, -1024.0h), half2(-1024.0h, -1024.0h), half2(-1536.0h, -1024.0h),
    half2(0.0h, -1536.0h), half2(128.0h, -1536.0h), half2(256.0h, -1536.0h), half2(384.0h, -1536.0h),
    half2(512.0h, -1536.0h), half2(768.0h, -1536.0h), half2(1024.0h, -1536.0h), half2(1536.0h, -1536.0h),
    half2(-0.0h, -1536.0h), half2(-128.0h, -1536.0h), half2(-256.0h, -1536.0h), half2(-384.0h, -1536.0h),
    half2(-512.0h, -1536.0h), half2(-768.0h, -1536.0h), half2(-1024.0h, -1536.0h), half2(-1536.0h, -1536.0h)
};

// Decode one FP8 E4M3FN byte to 2^-8 * E4M3(b) in FP16, exact for all 254
// finite encodings; 0x7F/0xFF decode to quiet NaN.
inline half splash_nvfp4_e4m3_to_half_scaled(uchar b) {
  const half h = as_type<half>(ushort(((uint(b) & 0x7Fu) << 7) | ((uint(b) & 0x80u) << 8)));
  return (b & 0x7Fu) == 0x7Fu ? as_type<half>(ushort(0x7E00u)) : h;
}

// Decode one FP8 E4M3FN byte to float. Bit-exact for all 254 finite encodings;
// 0x7F/0xFF decode to NaN.
inline float splash_nvfp4_e4m3_to_float(uchar b) {
  if ((b & 0x7Fu) == 0x7Fu)
    return as_type<float>(0x7FC00000u);
  const half h = as_type<half>(ushort(((uint(b) & 0x7Fu) << 7) | ((uint(b) & 0x80u) << 8)));
  return float(h) * 256.0f;
}

// Encode a group's absolute maximum into an FP8 E4M3FN scale byte, matching
// clamp(amax / 6.0, 2^-9, 448.0).to(float8e4nv) with round-to-nearest-even,
// and 0x7F when amax is infinite or NaN (checked via IEEE-754 bits for fast-math safety).
inline uchar splash_nvfp4_encode_scale(float amax) {
  if ((as_type<uint>(amax) & 0x7FFFFFFFu) >= 0x7F800000u)
    return uchar(0x7Fu);
  const float val = clamp(amax * (1.0f / 6.0f), 1.0f / 512.0f, 448.0f);
  if (val < (1.0f / 64.0f)) {
    return uchar(clamp(uint(rint(val * 512.0f)), 1u, 8u));
  }
  const uint u = as_type<uint>(val);
  uint exp = ((u >> 23) & 0xFFu) - 120u;
  const uint mant = u & 0x7FFFFFu;
  const uint lsb = (mant >> 20) & 1u;
  const uint rounded = mant + 0x7FFFFu + lsb;
  exp += (rounded >> 23);
  const uint m3 = (rounded >> 20) & 0x7u;
  return uchar(min((exp << 3) | m3, 0x7Eu));
}

// Decode a 4-bit E2M1 nibble [0..15] to float.
inline float splash_nvfp4_e2m1(uint nibble) {
  return kSplashNvfp4E2M1[nibble & 0xFu];
}

// Quantize one value at E4M3 scale `s` to a 4-bit E2M1 nibble using vLLM's
// scaled-midpoint round-to-nearest-even rule.
inline uint splash_nvfp4_encode_nibble(float x, float s) {
  const float ax = abs(x);
  const uint code = uint(ax > 0.25f * s) + uint(ax >= 0.75f * s) +
                    uint(ax > 1.25f * s) + uint(ax >= 1.75f * s) +
                    uint(ax > 2.50f * s) + uint(ax >= 3.50f * s) +
                    uint(ax > 5.00f * s);
  const uint sign = (as_type<uint>(x) >> 31) & 1u;
  return code | (sign << 3);
}

// 16-lane subgroup amax across lanes [0..15] and [16..31] of a SIMD group.
// Compares IEEE-754 magnitude bits (order-preserving for non-negative floats,
// with NaN >= 0x7F800001u naturally dominating finite/Inf values) for fast-math safety.
inline float splash_nvfp4_group_amax(float x) {
  uint mag = as_type<uint>(x) & 0x7FFFFFFFu;
  mag = max(mag, simd_shuffle_xor(mag, 1));
  mag = max(mag, simd_shuffle_xor(mag, 2));
  mag = max(mag, simd_shuffle_xor(mag, 4));
  mag = max(mag, simd_shuffle_xor(mag, 8));
  return as_type<float>(mag);
}
