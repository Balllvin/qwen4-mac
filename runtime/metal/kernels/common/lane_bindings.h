#pragma once

#include "metal/abi/ExecutionGeometry.h"

// A batched kernel receives per-lane buffer GPU addresses in an AddressTable
// (constant ulong *table [[buffer(n)]]): lane_address<T>(table, index).
template <typename T>
inline device T *lane_address(constant ulong *table, uint index) {
  return reinterpret_cast<device T *>(table[index]);
}
