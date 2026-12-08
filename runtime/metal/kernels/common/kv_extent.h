#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// Kernels reach a KV page through its entry (abi/KvExtent.h): the GPU address
// of the extent that holds it, with the page's index in the low bits. Every
// kernel that touches KV pages forms the pointers to one KV head's slab of
// each of a page's tensors in one layer the same way, with
// SplashKvAddressing: splash_kv_offset places the layer's regions in the
// extent, whose 64-bit offsets it adds to the extent's address, and the page
// index functions of kv_paging.h place the page and the head in each region.

inline uint splash_kv_page_index(SplashKvPage page) {
  return uint(page) & SPLASH_KV_PAGE_INDEX_MASK;
}

inline device uchar *splash_kv_extent(SplashKvPage page, uint index) {
  return reinterpret_cast<device uchar *>(page - index);
}

// One page's bytes of keys (or values) and of their scales in one layer.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  static constexpr constant bool IsNvfp4 = is_same<CacheElement, SplashKvNvfp4>::value;
  static constexpr constant bool Quantized = is_same<CacheElement, int8_t>::value || IsNvfp4;
  static constexpr constant uint Data =
      IsNvfp4 ? KVHeads * SplashKvPageTokens * (HeadDim / 2)
              : KVHeads * SplashKvPageTokens * HeadDim * sizeof(CacheElement);
  static constexpr constant uint Scale =
      IsNvfp4     ? KVHeads * SplashKvPageTokens * (HeadDim / 16)
      : Quantized ? KVHeads * SplashKvPageTokens * sizeof(float)
                  : 0;
};

// One KV head's slab of each tensor of a page; BF16 has no scales.
template <typename CacheElement> struct SplashKvPageTensors {
  using StorageElement =
      conditional_t<is_same<CacheElement, SplashKvNvfp4>::value, uchar, CacheElement>;
  using ScaleElement =
      conditional_t<is_same<CacheElement, SplashKvNvfp4>::value, uchar, float>;
  device StorageElement *keys;
  device StorageElement *values;
  device ScaleElement *key_scales;
  device ScaleElement *value_scales;
};

template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvAddressing {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Tensors = SplashKvPageTensors<CacheElement>;
  uint layer_offset;
  uint head;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  SplashKvAddressing(SplashKvLayer kv, uint kv_head)
      : layer_offset(kv.offset), head(kv_head),
        key_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                           0, SPLASH_KV_KEY_SCALES, 0)),
        values_offset(splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                       0, SPLASH_KV_VALUES, 0)),
        value_scales_offset(splash_kv_offset(kv.extent_pages, Bytes::Data,
                                             Bytes::Scale, 0,
                                             SPLASH_KV_VALUE_SCALES, 0)) {}

  Tensors page(SplashKvPage entry) const {
    const uint index = splash_kv_page_index(entry);
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    Tensors tensors{};
    if constexpr (Bytes::IsNvfp4) {
      const ulong data_base = (ulong(index) * KVHeads + head) * SplashKvPageTokens * (HeadDim / 2);
      const ulong scale_base = (ulong(index) * KVHeads + head) * SplashKvPageTokens * (HeadDim / 16);
      tensors.keys = reinterpret_cast<device uchar *>(region) + data_base;
      tensors.values = reinterpret_cast<device uchar *>(region + values_offset) + data_base;
      tensors.key_scales = reinterpret_cast<device uchar *>(region + key_scales_offset) + scale_base;
      tensors.value_scales = reinterpret_cast<device uchar *>(region + value_scales_offset) + scale_base;
    } else {
      tensors.keys = reinterpret_cast<device CacheElement *>(region) +
                     splash_kv_key_index<KVHeads, HeadDim>(index, head, 0, 0);
      tensors.values = reinterpret_cast<device CacheElement *>(region + values_offset) +
                       splash_kv_value_index<KVHeads, HeadDim>(index, head, 0, 0);
      if constexpr (Bytes::Quantized) {
        const ulong scale_index = splash_q8_scale_index<KVHeads>(index, head, 0);
        tensors.key_scales =
            reinterpret_cast<device float *>(region + key_scales_offset) + scale_index;
        tensors.value_scales =
            reinterpret_cast<device float *>(region + value_scales_offset) + scale_index;
      }
    }
    return tensors;
  }
};
