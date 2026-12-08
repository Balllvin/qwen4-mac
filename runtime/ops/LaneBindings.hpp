#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/CommandGraph.hpp"

#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::ops {

namespace detail {

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
buildLaneAddressTable(std::initializer_list<std::span<const metal::MetalBuffer>> spans) {
  const auto first = *spans.begin();
  if (first.empty() || first.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("lane bindings must name 1 to every lane");
  for (const auto span : spans)
    if (span.size() != first.size())
      throw std::invalid_argument("lane bindings must cover every lane");
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(first.size() * spans.size());
  for (const auto span : spans) table->insert(table->end(), span.begin(), span.end());
  return table;
}

} // namespace detail

// Builds an AddressTable of per-lane buffers for batched kernels
// (CommandGraph::addresses), eliminating fixed per-lane buffer bindings.
inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::span<const metal::MetalBuffer> first) {
  return detail::buildLaneAddressTable({first});
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::span<const metal::MetalBuffer> first,
                 std::span<const metal::MetalBuffer> second) {
  return detail::buildLaneAddressTable({first, second});
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneAddressTable(std::span<const metal::MetalBuffer> first,
                 std::span<const metal::MetalBuffer> second,
                 std::span<const metal::MetalBuffer> third) {
  return detail::buildLaneAddressTable({first, second, third});
}

} // namespace splash::ops
