#pragma once

#include "graph_internal.hpp"

namespace kamerton::kokkos::engine::detail {

/** One accessor for matrix-only and affine output projections. */
template <backend::DeviceComputeElement Element>
const backend::DeviceStorage<Element> &
output_storage(const OutputProjection<Element> &output) {
  return std::visit(
      [](const auto &result) -> const backend::DeviceStorage<Element> & {
        if constexpr (requires { result.result(); }) {
          return result.result();
        } else {
          return result.values();
        }
      },
      output);
}

template <backend::DeviceComputeElement Element>
const ::kamerton::configuration::TensorShape &
output_shape(const OutputProjection<Element> &output) {
  return std::visit(
      [](const auto &result) -> const ::kamerton::configuration::TensorShape & {
        return result.shape();
      },
      output);
}

template <backend::DeviceComputeElement Element>
backend::BasicDeviceTensorView<Element>
output_view(const OutputProjection<Element> &output) {
  return canonical_view(output_storage(output), output_shape(output));
}

} // namespace kamerton::kokkos::engine::detail
