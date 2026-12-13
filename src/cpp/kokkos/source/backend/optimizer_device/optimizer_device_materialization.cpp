#include "optimizer_device_internal.hpp"

#include <array>
#include <bit>
#include <string>
#include <utility>

#include "../../optimizer/device_program/q8_codebook_words.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::optimizer::detail {
namespace {

struct MaterializedViewSpec final {
  const char *fence_label;
  const char *alias_message;
  bool explicit_upload = false;
};

template <typename Storage>
[[nodiscard]] OptimizerTensorView
finalize_materialized_view(Storage storage,
                           const backend::DeviceTensorView &anchor,
                           const ::kamerton::configuration::TensorShape &shape,
                           const backend::DeviceExecutionSpace &execution_space,
                           const MaterializedViewSpec &spec) {
  execution_space.fence(spec.fence_label);
  if (static_cast<const void *>(storage.data()) ==
      static_cast<const void *>(anchor.storage().data())) {
    throw OptimizerError(OptimizerErrorCode::invalid_state, spec.alias_message);
  }
  record_private_allocation();
  require_completion_control();
  if (spec.explicit_upload) {
    record_explicit_upload();
  }
  return owned_view(std::move(storage), shape);
}

template <typename Storage>
[[nodiscard]] OptimizerTensorView materialize_uniform_typed_view(
    typename Storage::non_const_value_type fill_value,
    const UniformViewRequest &request, const backend::DeviceTensorView &anchor,
    std::size_t extent, const backend::DeviceExecutionSpace &execution_space) {
  Storage storage(std::string(request.allocation_label), extent);
  Kokkos::deep_copy(execution_space, storage, fill_value);
  return finalize_materialized_view(
      std::move(storage), anchor, request.shape, execution_space,
      {
          .fence_label = "Kamerton optimizer uniform fill completion",
          .alias_message = "optimizer output aliases its device anchor",
      });
}

template <typename Storage, typename FillFn>
[[nodiscard]] OptimizerTensorView
upload_typed_state_view(std::string_view allocation_label, std::size_t extent,
                        const backend::DeviceTensorView &anchor,
                        const ::kamerton::configuration::TensorShape &shape,
                        const backend::DeviceExecutionSpace &execution_space,
                        const FillFn &fill_host) {
  Storage storage(std::string(allocation_label), extent);
  const auto host = Kokkos::create_mirror_view(storage);
  fill_host(host);
  Kokkos::deep_copy(execution_space, storage, host);
  return finalize_materialized_view(
      std::move(storage), anchor, shape, execution_space,
      {
          .fence_label = "Kamerton optimizer state upload completion",
          .alias_message = "optimizer upload aliases its device anchor",
          .explicit_upload = true,
      });
}

} // namespace

OptimizerTensorView
materialize_fresh_uniform_view(const UniformViewRequest &request) {
  require_runtime();
  if (request.device_anchor == nullptr ||
      (request.element_data_type != contracts::ElementDataType::binary32 &&
       request.element_data_type != contracts::ElementDataType::unsigned8)) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "uniform optimizer view request is incomplete");
  }
  const backend::DeviceTensorView anchor = request.device_anchor->view();
  const std::size_t extent = native_extent(
      request.shape.checked_element_count(), "uniform optimizer view extent");
  const backend::DeviceExecutionSpace execution_space;
  if (request.element_data_type == contracts::ElementDataType::binary32) {
    return materialize_uniform_typed_view<backend::DeviceFloatStorage>(
        std::bit_cast<float>(request.fill_storage_bits), request, anchor,
        extent, execution_space);
  }
  if (request.fill_storage_bits > 255U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer uint8 fill does not fit its storage");
  }
  return materialize_uniform_typed_view<DeviceByteStorage>(
      static_cast<std::uint8_t>(request.fill_storage_bits), request, anchor,
      extent, execution_space);
}

void validate_finite_parameter_views(
    std::span<const engine::ParameterRegistryEntry> parameters) {
  require_runtime();
  const backend::DeviceExecutionSpace execution_space;
  DeviceStatusStorage const status("kamerton_adamw32_create_status");
  Kokkos::deep_copy(execution_space, status, 0U);
  using Range = Kokkos::RangePolicy<backend::DeviceExecutionSpace,
                                    Kokkos::IndexType<std::uint64_t>>;
  for (const engine::ParameterRegistryEntry &parameter : parameters) {
    const backend::DeviceTensorView view = parameter.view();
    const std::uint64_t extent = parameter.shape().checked_element_count();
    Kokkos::parallel_for("kamerton_adamw32_validate_parameter",
                         Range(execution_space, 0U, extent),
                         device_program::ValidateFinite{
                             .values = view.storage(),
                             .status = status,
                         });
    require_successful_launch("AdamW32 parameter validation");
  }
  execution_space.fence("Kamerton optimizer validation completion");
  require_clean_status(status);
}
std::vector<std::byte>
download_explicit_state_view(const OptimizerTensorView &view,
                             std::uint64_t expected_byte_count,
                             StateTransferPurpose purpose) {
  require_runtime();
  require_transfer_purpose(purpose);
  if (byte_count(view.descriptor().shape(),
                 view.descriptor().element_data_type()) !=
      expected_byte_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer download byte count differs");
  }
  std::vector<std::byte> payload(
      native_extent(expected_byte_count, "optimizer download extent"));
  if (view.descriptor().element_data_type() ==
      contracts::ElementDataType::binary32) {
    const backend::ConstDeviceFloatStorage storage =
        authenticated_float_storage(view);
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, storage);
    std::size_t offset = 0U;
    for (std::size_t index = 0U; index < host.extent(0); ++index) {
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(host(index));
      payload[offset++] = static_cast<std::byte>(bits & 0xffU);
      payload[offset++] = static_cast<std::byte>((bits >> 8U) & 0xffU);
      payload[offset++] = static_cast<std::byte>((bits >> 16U) & 0xffU);
      payload[offset++] = static_cast<std::byte>((bits >> 24U) & 0xffU);
    }
  } else if (view.descriptor().element_data_type() ==
             contracts::ElementDataType::unsigned8) {
    const ConstDeviceByteStorage storage = authenticated_byte_storage(view);
    const auto host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, storage);
    for (std::size_t index = 0U; index < host.extent(0); ++index) {
      payload[index] = static_cast<std::byte>(host(index));
    }
  } else {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer download dtype is unsupported");
  }
  record_explicit_download();
  return payload;
}

OptimizerTensorView upload_authenticated_state_view(
    const engine::ParameterRegistryEntry &device_anchor,
    ::kamerton::configuration::TensorShape shape,
    contracts::ElementDataType element_data_type,
    std::span<const std::byte> payload, StateTransferPurpose purpose,
    std::string_view allocation_label) {
  require_runtime();
  require_transfer_purpose(purpose);
  const backend::DeviceTensorView anchor = device_anchor.view();
  if (element_data_type != contracts::ElementDataType::binary32 &&
      element_data_type != contracts::ElementDataType::unsigned8) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer upload dtype is unsupported");
  }
  const std::uint64_t expected = byte_count(shape, element_data_type);
  if (payload.size() != expected) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "optimizer upload payload differs from its descriptor");
  }
  const std::size_t extent =
      native_extent(shape.checked_element_count(), "optimizer upload extent");
  const backend::DeviceExecutionSpace execution_space;
  if (element_data_type == contracts::ElementDataType::binary32) {
    return upload_typed_state_view<backend::DeviceFloatStorage>(
        allocation_label, extent, anchor, shape, execution_space,
        [&](const auto &host) {
          for (std::size_t index = 0U; index < extent; ++index) {
            host(index) = std::bit_cast<float>(
                ::kamerton::tensorpack::serialization::
                    read_little_endian_u32_at(payload, index));
          }
        });
  }
  return upload_typed_state_view<DeviceByteStorage>(
      allocation_label, extent, anchor, shape, execution_space,
      [&](const auto &host) {
        for (std::size_t index = 0U; index < extent; ++index) {
          host(index) = std::to_integer<std::uint8_t>(payload[index]);
        }
      });
}

std::vector<std::byte>
materialize_q8_codebook_for_testing(OptimizerMomentKind kind) {
  require_runtime();
  constexpr std::uint64_t entry_count = 256U;
  backend::DeviceFloatStorage storage("kamerton_q8_codebook_kat", entry_count);
  const backend::DeviceExecutionSpace execution_space;
  using Range = Kokkos::RangePolicy<backend::DeviceExecutionSpace,
                                    Kokkos::IndexType<std::uint64_t>>;
  Kokkos::parallel_for("kamerton_materialize_q8_codebook",
                       Range(execution_space, 0U, entry_count),
                       device_program::MaterializeQ8Codebook{
                           .output = storage,
                           .kind = kind == OptimizerMomentKind::first
                                       ? std::uint8_t{0U}
                                       : std::uint8_t{1U},
                       });
  require_successful_launch("q8 codebook materialization");
  execution_space.fence("Kamerton q8 codebook KAT completion");
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 1U>{entry_count});
  return download_explicit_state_view(owned_view(std::move(storage), shape),
                                      entry_count * sizeof(float),
                                      StateTransferPurpose::diagnostic);
}
} // namespace kamerton::kokkos::optimizer::detail
