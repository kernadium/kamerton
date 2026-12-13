#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../kernels/rms_norm_validation.hpp"
#include "../../kernels/softmax_cross_entropy_validation.hpp"
#include "../device_storage/device_tensor_views.hpp"
#include "hip_device_executor.hpp"

namespace kamerton::hip::backend::detail {

template <typename Element> class DeviceBuffer;

[[nodiscard]] std::uint32_t checked_grid_dimension(std::uint64_t value,
                                                   std::string_view role);

/** Complete the queued one-word status read before reporting its refusal.
 * Launch checks and result downloads stay at their original call sites. */
void complete_nonfinite_device_status(const DeviceBuffer<std::uint32_t> &status,
                                      const DeviceContext &context);

/** Refuses any non-clean device status word in `statuses`. */
void require_clean_nonfinite_statuses(std::span<const std::uint32_t> statuses);

/** Refuses any class index at or above `output_width`. */
using kernels::detail::validate_class_indices;

void require_contiguous_row_major_view(
    const contracts::TensorViewDescriptor &descriptor,
    std::string_view message);

void require_contiguous_row_major_geometry(
    const contracts::TensorViewDescriptor &actual,
    const ::kamerton::configuration::TensorShape &expected_shape,
    std::string_view message);

void require_graph_execution_configuration(
    const configuration::ExecutionConfiguration &configuration);

void select_graph_compute_storage(
    const configuration::ExecutionConfiguration &configuration,
    DeviceContext &context);

/** The bf16 route identity: bf16 compute and storage, fp32 accumulation
 * and master (NUMERICS-001 mode_table.bf16), for exactly one provider and
 * mode. */
void require_bf16_execution_configuration(
    const configuration::ExecutionConfiguration &configuration,
    std::string_view provider_id);

void require_device_binding(
    const configuration::ExecutionConfiguration &configuration,
    std::string_view runtime_architecture);

[[nodiscard]] std::size_t native_extent(std::uint64_t extent,
                                        std::string_view role);

[[nodiscard]] std::size_t
native_element_count(const ::kamerton::configuration::TensorShape &shape,
                     std::string_view role);

[[nodiscard]] DeviceMatrixView project_device_matrix_view(
    DeviceComputeReadPointer values,
    const contracts::TensorViewDescriptor &descriptor) noexcept;

[[nodiscard]] DeviceMatrixView
contiguous_device_matrix_view(DeviceComputeReadPointer values,
                              std::uint32_t columns) noexcept;

[[nodiscard]] DeviceVectorView make_device_vector_view(
    DeviceComputeReadPointer values,
    const contracts::TensorViewDescriptor &descriptor) noexcept;

[[nodiscard]] DeviceUInt32VectorView make_device_uint32_vector_view(
    const std::uint32_t *values,
    const contracts::TensorViewDescriptor &descriptor) noexcept;

[[nodiscard]] std::vector<float>
stage_physical_storage(const dtypes::TensorView<float> &view);
void stage_physical_storage_into(const dtypes::TensorView<float> &view,
                                 std::span<float> staged);

[[nodiscard]] std::vector<std::uint32_t>
stage_physical_storage(const dtypes::TensorView<std::uint32_t> &view);

/** Physical bf16 storage positions as raw codes; every logical value is
 * admitted finite on the host first. */
[[nodiscard]] std::vector<std::uint16_t>
stage_physical_storage(const dtypes::TensorView<dtypes::BFloat16> &view);

[[nodiscard]] DeviceTensorView
make_device_tensor_view(DeviceComputeReadPointer values,
                        const contracts::TensorViewDescriptor &descriptor);

[[nodiscard]] DeviceBf16TensorView
make_device_tensor_view(const std::uint16_t *codes,
                        const contracts::TensorViewDescriptor &descriptor);

/** Admits downloaded bf16 codes as finite bf16 values or throws. */
[[nodiscard]] std::vector<dtypes::BFloat16>
admit_finite_bf16(std::span<const std::uint16_t> codes);

void require_finite(std::span<const float> values);

struct CheckedDeviceDownload final {
  std::reference_wrapper<const DeviceBuffer<float>> device;
  std::reference_wrapper<std::vector<float>> host;
};

/** Downloads each device output asynchronously, completes and checks the
 * non-finite device status word, then verifies every host output is finite. */
void download_and_require_finite(
    const DeviceBuffer<std::uint32_t> &nonfinite_status,
    const DeviceContext &context,
    std::initializer_list<CheckedDeviceDownload> outputs);

using kernels::detail::require_compute_epsilon;

[[nodiscard]] DeviceRouteEvidence
make_route_evidence(const configuration::ExecutionConfiguration &configuration,
                    std::string device_name, std::string architecture,
                    std::string numeric_route, std::string reduction_route,
                    std::string_view contraction_policy);

} // namespace kamerton::hip::backend::detail
