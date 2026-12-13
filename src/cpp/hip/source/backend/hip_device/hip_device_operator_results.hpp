#pragma once

#include "hip_device_result_storage.hpp"
#include "hip_device_types.hpp"

namespace kamerton::hip::backend {

/** Actual library/backend of a vendor product, not matrix-unit qualification.
 * Kernel/index/workspace identify hipBLASLt's selected solution. */
struct ProviderSolutionEvidence final {
  std::string library = "hipblaslt";
  std::string backend = "hipblaslt";
  std::string kernel_name;
  std::optional<std::int32_t> solution_index;
  std::optional<std::uint64_t> workspace_bytes;
};

/** Fresh canonical row-major output of one bf16-operand device product.
 * `Element` is bf16 for the compute-mode store and fp32 for the
 * matrix_weight_gradient store (NUMERICS-001 operation_table). The provider
 * evidence identifies the executed library and its available solution facts. */
template <typename Element> struct DeviceBf16MatrixProductResult final {
  dtypes::OwnedTensor<Element> result;
  contracts::TensorViewClass left_view_class{};
  contracts::TensorViewClass right_view_class{};
  MatrixStorageOrder left_storage_order{};
  MatrixStorageOrder right_storage_order{};
  DeviceRouteEvidence route;
  ProviderSolutionEvidence provider_solution;
};

/** Fresh canonical bf16 output from one ordinary device conversion. */
struct DeviceBf16DTypeConversionResult final {
  dtypes::OwnedTensor<dtypes::BFloat16> result;
  contracts::TensorViewClass source_view_class{};
  /** Named by the converting executor member after the conversion. */
  DeviceRouteEvidence route{};
};

} // namespace kamerton::hip::backend
