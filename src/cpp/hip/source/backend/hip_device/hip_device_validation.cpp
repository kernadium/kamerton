#include "hip_device_validation.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <new>
#include <span>
#include <utility>

#include "../../kernels/numeric_kernel_internal.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "hip_device_resources.hpp"
#include "hip_execution_routes.hpp"

namespace kamerton::hip::backend::detail {
namespace {

template <typename View>
void copy_tensor_layout(View &result,
                        const contracts::TensorViewDescriptor &descriptor) {
  const auto dimensions = descriptor.shape().dimensions();
  const auto strides = descriptor.strides_elements();
  for (std::size_t axis = 0U; axis < dimensions.size(); ++axis) {
    result.dimensions[axis] = dimensions[axis];
    result.strides[axis] = strides[axis];
  }
}

template <typename View, typename Pointer>
[[nodiscard]] View
make_vector_view(Pointer values,
                 const contracts::TensorViewDescriptor &descriptor) noexcept {
  return {
      .values = values,
      .offset = descriptor.storage_offset_elements(),
      .stride = descriptor.strides_elements()[0U],
  };
}

/** Allocate the complete physical store, including zero-initialized padding,
 * with the same bounded extent and typed failures for every ingress dtype. */
template <typename StorageValue>
[[nodiscard]] std::vector<StorageValue>
allocate_physical_storage(const contracts::TensorViewDescriptor &descriptor) {
  const std::size_t extent =
      native_extent(descriptor.storage_extent_elements(), "tensor storage");
  std::vector<StorageValue> staged;
  try {
    staged.resize(extent);
  } catch (const std::bad_alloc &) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "tensor storage staging allocation failed");
  } catch (const std::length_error &) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "tensor storage staging length is invalid");
  }
  return staged;
}

/** Stage logical values at their physical offsets without reading padding. */
template <typename Element, typename StorageValue, typename Convert>
void copy_logical_to_physical(const dtypes::TensorView<Element> &view,
                              std::span<StorageValue> staged,
                              const Convert &convert) {
  const auto &descriptor = view.descriptor();
  kernels::detail::for_each_logical_index(
      descriptor.shape(),
      [&](std::size_t, std::span<const std::uint64_t> logical_index) {
        staged[descriptor.storage_index(logical_index)] =
            convert(view.value_at(logical_index));
      });
}

} // namespace

std::uint32_t checked_grid_dimension(std::uint64_t value,
                                     std::string_view role) {
  if (value == 0U || value > std::numeric_limits<std::uint32_t>::max()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             std::string(role) + " exceeds HIP grid range");
  }
  return static_cast<std::uint32_t>(value);
}

void complete_nonfinite_device_status(
    const DeviceBuffer<std::uint32_t> &device_status,
    const DeviceContext &context) {
  std::array<std::uint32_t, 1U> status{};
  device_status.download(status, context.stream());
  context.synchronize();
  require_clean_nonfinite_device_status(status.front());
}

void require_clean_nonfinite_statuses(std::span<const std::uint32_t> statuses) {
  for (const std::uint32_t status : statuses) {
    require_clean_nonfinite_device_status(status);
  }
}

void require_contiguous_row_major_view(
    const contracts::TensorViewDescriptor &descriptor,
    std::string_view message) {
  if (descriptor.view_class() !=
      contracts::TensorViewClass::contiguous_zero_offset_row_major) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent, message);
  }
}

void require_contiguous_row_major_geometry(
    const contracts::TensorViewDescriptor &actual,
    const ::kamerton::configuration::TensorShape &expected_shape,
    std::string_view message) {
  if (actual.view_class() !=
          contracts::TensorViewClass::contiguous_zero_offset_row_major ||
      !kernels::detail::same_shape(actual.shape(), expected_shape)) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent, message);
  }
}

namespace {

/** Admits exactly one HIP route identity: this engine and backend, the given
 * provider, fp32 master and accumulation, the route's compute and storage
 * dtype, and forbidden materialization. */
void require_route_configuration(
    const configuration::ExecutionConfiguration &configuration,
    std::string_view provider_id,
    configuration::NumericDataType compute_data_type,
    std::string_view refusal) {
  const bool identity_matches =
      configuration.target().engine_id == hip_execution_routes.engine_id &&
      configuration.target().backend_id == hip_execution_routes.backend_id &&
      configuration.target().provider_id == provider_id;
  const bool numeric_profile_matches =
      configuration.data_types().master ==
          configuration::NumericDataType::fp32 &&
      configuration.data_types().compute == compute_data_type &&
      configuration.data_types().accumulation ==
          configuration::NumericDataType::fp32 &&
      configuration.data_types().storage == compute_data_type;
  if (!identity_matches || !numeric_profile_matches ||
      configuration.materialization_permission() != "forbid") {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration, refusal);
  }
}

} // namespace

void require_bf16_execution_configuration(
    const configuration::ExecutionConfiguration &configuration,
    std::string_view provider_id) {
  require_route_configuration(
      configuration, provider_id, hip_execution_routes.bf16.compute_data_type,
      "HIP bf16 route cannot execute the requested identity or dtype");
}

void require_graph_execution_configuration(
    const configuration::ExecutionConfiguration &configuration) {
  require_bf16_execution_configuration(configuration,
                                       hip_execution_routes.bf16.provider_id);
}

void require_device_binding(
    const configuration::ExecutionConfiguration &configuration,
    std::string_view runtime_architecture) {
  const std::string_view requested_device = configuration.target().device_id;
  const bool architecture_matches =
      hip_device_identity_matches(runtime_architecture, requested_device);
  if (configuration.target().target_id != hip_execution_routes.target_id ||
      !architecture_matches) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::unsupported_execution_configuration,
        "HIP exemplar target or device identity differs from the runtime");
  }
}

void select_graph_compute_storage(
    const configuration::ExecutionConfiguration &configuration,
    DeviceContext &context) {
  require_graph_execution_configuration(configuration);
  context.select_compute_storage(ComputeStorage::bfloat16);
}

std::size_t native_extent(std::uint64_t extent, std::string_view role) {
  if (extent == 0U || extent > static_cast<std::uint64_t>(
                                   std::numeric_limits<std::size_t>::max())) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             std::string(role) + " extent exceeds size_t");
  }
  return static_cast<std::size_t>(extent);
}

std::size_t
native_element_count(const ::kamerton::configuration::TensorShape &shape,
                     std::string_view role) {
  return native_extent(shape.checked_element_count(), role);
}

DeviceMatrixView project_device_matrix_view(
    DeviceComputeReadPointer values,
    const contracts::TensorViewDescriptor &descriptor) noexcept {
  const auto strides = descriptor.strides_elements();
  return {
      .values = values,
      .offset = descriptor.storage_offset_elements(),
      .row_stride = strides[0U],
      .column_stride = strides[1U],
  };
}

DeviceMatrixView contiguous_device_matrix_view(DeviceComputeReadPointer values,
                                               std::uint32_t columns) noexcept {
  return {
      .values = values,
      .offset = 0U,
      .row_stride = columns,
      .column_stride = 1U,
  };
}

DeviceVectorView make_device_vector_view(
    DeviceComputeReadPointer values,
    const contracts::TensorViewDescriptor &descriptor) noexcept {
  return make_vector_view<DeviceVectorView>(values, descriptor);
}

DeviceUInt32VectorView make_device_uint32_vector_view(
    const std::uint32_t *values,
    const contracts::TensorViewDescriptor &descriptor) noexcept {
  return make_vector_view<DeviceUInt32VectorView>(values, descriptor);
}

std::vector<float>
stage_physical_storage(const dtypes::TensorView<float> &view) {
  const auto &descriptor = view.descriptor();
  auto staged = allocate_physical_storage<float>(descriptor);
  stage_physical_storage_into(view, staged);
  return staged;
}

void stage_physical_storage_into(const dtypes::TensorView<float> &view,
                                 std::span<float> staged) {
  const auto &descriptor = view.descriptor();
  if (staged.size() != descriptor.storage_extent_elements()) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "resident input physical storage extent changed");
  }
  std::ranges::fill(staged, 0.0F);
  copy_logical_to_physical(view, staged,
                           kernels::detail::NumericStorage<float>::load);
}

std::vector<std::uint32_t>
stage_physical_storage(const dtypes::TensorView<std::uint32_t> &view) {
  const auto &descriptor = view.descriptor();
  auto staged = allocate_physical_storage<std::uint32_t>(descriptor);
  copy_logical_to_physical(view, std::span(staged),
                           [](std::uint32_t value) { return value; });
  return staged;
}

std::vector<std::uint16_t>
stage_physical_storage(const dtypes::TensorView<dtypes::BFloat16> &view) {
  const auto &descriptor = view.descriptor();
  auto staged = allocate_physical_storage<std::uint16_t>(descriptor);
  copy_logical_to_physical(view, std::span(staged), [](dtypes::BFloat16 value) {
    static_cast<void>(
        kernels::detail::NumericStorage<dtypes::BFloat16>::load(value));
    return value.bits();
  });
  return staged;
}

namespace {

template <typename View, auto DataMember, typename Pointer>
[[nodiscard]] View
build_device_tensor_view(Pointer data,
                         const contracts::TensorViewDescriptor &descriptor) {
  View result{};
  result.*DataMember = data;
  result.offset = descriptor.storage_offset_elements();
  result.rank = descriptor.shape().rank();
  copy_tensor_layout(result, descriptor);
  return result;
}

} // namespace

DeviceTensorView
make_device_tensor_view(DeviceComputeReadPointer values,
                        const contracts::TensorViewDescriptor &descriptor) {
  return build_device_tensor_view<DeviceTensorView, &DeviceTensorView::values>(
      values, descriptor);
}

DeviceBf16TensorView
make_device_tensor_view(const std::uint16_t *codes,
                        const contracts::TensorViewDescriptor &descriptor) {
  return build_device_tensor_view<DeviceBf16TensorView,
                                  &DeviceBf16TensorView::codes>(codes,
                                                                descriptor);
}

std::vector<dtypes::BFloat16>
admit_finite_bf16(std::span<const std::uint16_t> codes) {
  std::vector<dtypes::BFloat16> values;
  values.reserve(codes.size());
  for (const std::uint16_t code : codes) {
    const auto value = dtypes::BFloat16::from_bits(code);
    static_cast<void>(
        kernels::detail::NumericStorage<dtypes::BFloat16>::load(value));
    values.push_back(value);
  }
  return values;
}

void require_finite(std::span<const float> values) {
  for (const float value : values) {
    static_cast<void>(kernels::detail::NumericStorage<float>::load(value));
  }
}

void download_and_require_finite(
    const DeviceBuffer<std::uint32_t> &nonfinite_status,
    const DeviceContext &context,
    std::initializer_list<CheckedDeviceDownload> outputs) {
  for (const auto &output : outputs) {
    output.device.get().download(output.host.get(), context.stream());
  }
  complete_nonfinite_device_status(nonfinite_status, context);
  for (const auto &output : outputs) {
    require_finite(output.host.get());
  }
}

DeviceRouteEvidence
make_route_evidence(const configuration::ExecutionConfiguration &configuration,
                    std::string device_name, std::string architecture,
                    std::string numeric_route, std::string reduction_route,
                    std::string_view contraction_policy) {
  std::string policy(contraction_policy);
  const bool host_result_admission =
      numeric_route.starts_with("hipblaslt_bf16_matrix_");
  const bool dtype_conversion_route =
      numeric_route.starts_with("hip_dtype_conversion_");
  if (!host_result_admission && !dtype_conversion_route &&
      configuration.data_types().compute ==
          configuration::NumericDataType::bf16 &&
      configuration.target().provider_id ==
          hip_execution_routes.bf16.provider_id) {
    numeric_route =
        "vendor_bf16_fp32_accumulation_native_fp32_statistics_" + numeric_route;
    reduction_route =
        "actual_per_product_vendor_matrix_reduction_" + reduction_route;
    policy =
        "provider_selected_matrix_contraction_project_elementwise_" + policy;
  }
  // provider_id is the configured dispatch identity (hipBLASLt first), not
  // the library of every BF16 matrix. Each completed vendor call emits its
  // actual library/backend to captured stderr without changing the protocol.
  return {
      .backend_id = configuration.target().backend_id,
      .provider_id = configuration.target().provider_id,
      .configuration_id = configuration.target().configuration_id,
      .requested_target_id = configuration.target().target_id,
      .requested_device_id = configuration.target().device_id,
      .runtime_device_name = std::move(device_name),
      .runtime_architecture = std::move(architecture),
      .numeric_route = std::move(numeric_route),
      .reduction_route = std::move(reduction_route),
      .contraction_policy = std::move(policy),
      .nonfinite_status_route =
          host_result_admission
              ? "host_finite_result_admission_before_publication"
              : "device_uint32_atomic_or_persistent_nonfinite_status",
      .layout_materialization_count = 0U,
  };
}

} // namespace kamerton::hip::backend::detail
