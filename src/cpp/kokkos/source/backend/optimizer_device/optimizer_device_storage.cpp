#include "../device_storage/device_tensor_internal.hpp"
#include "optimizer_device_internal.hpp"

#include <limits>
#include <memory>
#include <string>
#include <utility>

namespace kamerton::kokkos::optimizer::detail {
namespace {
class KokkosOptimizerStorage final : public OptimizerDeviceStorage {
public:
  explicit KokkosOptimizerStorage(backend::DeviceFloatStorage storage)
      : storage_(std::move(storage)) {}
  explicit KokkosOptimizerStorage(DeviceByteStorage storage)
      : storage_(std::move(storage)) {}

  template <typename Storage>
  [[nodiscard]] const Storage *typed_storage() const {
    return std::get_if<Storage>(&storage_);
  }

private:
  std::variant<backend::DeviceFloatStorage, DeviceByteStorage> storage_;
};

struct Instrumentation final {
  DevicePortFailurePoint failure = DevicePortFailurePoint::none;
  std::uint64_t private_allocations = 0U;
  DevicePortTransferCounts transfers{
      .explicit_downloads = 0U,
      .explicit_uploads = 0U,
  };
};

Instrumentation &instrumentation() noexcept {
  thread_local Instrumentation state;
  return state;
}

[[noreturn]] void fail_injected(std::string_view point) {
  instrumentation().failure = DevicePortFailurePoint::none;
  throw OptimizerError(OptimizerErrorCode::runtime_failure,
                       std::string("injected optimizer adapter failure ") +
                           std::string(point));
}

template <typename Storage>
[[nodiscard]] OptimizerTensorView
make_owned_view(Storage storage,
                const ::kamerton::configuration::TensorShape &shape,
                contracts::ElementDataType dtype) {
  auto owner = std::make_shared<KokkosOptimizerStorage>(std::move(storage));
  const std::uint64_t extent = shape.checked_element_count();
  const auto *stored = owner->template typed_storage<Storage>();
  const contracts::TensorViewDescriptor descriptor =
      contracts::TensorViewDescriptor::contiguous(
          shape, extent, contracts::StorageIdentity::for_owner(*stored), dtype);
  return OptimizerDeviceViewAccess::view(std::move(owner), descriptor);
}

struct AuthenticationMessages final {
  const char *foreign_owner;
  const char *descriptor_mismatch;
};

template <typename Storage>
[[nodiscard]] decltype(auto)
authenticate_storage(const OptimizerTensorView &view,
                     contracts::ElementDataType expected_dtype,
                     const AuthenticationMessages &messages) {
  const auto owner = std::dynamic_pointer_cast<const KokkosOptimizerStorage>(
      OptimizerDeviceViewAccess::storage(view));
  if (!owner || owner->template typed_storage<Storage>() == nullptr) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         messages.foreign_owner);
  }
  const Storage &storage = *owner->template typed_storage<Storage>();
  const contracts::TensorViewDescriptor &descriptor = view.descriptor();
  if (descriptor.element_data_type() != expected_dtype ||
      descriptor.storage_offset_elements() != 0U ||
      descriptor.storage_extent_elements() != storage.extent(0) ||
      descriptor.shape().checked_element_count() != storage.extent(0) ||
      descriptor.storage_identity() !=
          contracts::StorageIdentity::for_owner(storage) ||
      descriptor.view_class() !=
          contracts::TensorViewClass::contiguous_zero_offset_row_major) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         messages.descriptor_mismatch);
  }
  return storage;
}

template <typename Storage>
[[nodiscard]] Storage upload_reset_payload(
    std::span<const typename Storage::non_const_value_type> values,
    std::string_view label) {
  auto storage =
      backend::detail::upload_host_storage<Storage>(values, std::string(label));
  record_private_allocation();
  record_explicit_upload();
  return storage;
}
} // namespace

inline namespace device_adapter_internal {
[[nodiscard]] DeviceFreezeStorage
materialize_freeze_control(const backend::DeviceExecutionSpace &execution_space,
                           std::size_t cohort_extent,
                           std::span<const std::uint64_t> selected) {
  std::uint64_t previous = 0U;
  bool first = true;
  for (const auto ordinal : selected) {
    if (ordinal >= cohort_extent || (!first && ordinal <= previous)) {
      throw OptimizerError(
          OptimizerErrorCode::invalid_freeze_selection,
          "backend freeze control is not bounded sorted unique");
    }
    previous = ordinal;
    first = false;
  }
  DeviceFreezeStorage frozen(
      Kokkos::view_alloc(execution_space, "kamerton_adamw32_frozen_cohorts"),
      cohort_extent);
  if (selected.empty()) {
    Kokkos::deep_copy(execution_space, frozen, std::uint8_t{0U});
    return frozen;
  }
  const auto control = Kokkos::create_mirror_view(frozen);
  for (std::size_t index = 0U; index < cohort_extent; ++index) {
    control(index) = 0U;
  }
  for (const auto ordinal : selected) {
    control(static_cast<std::size_t>(ordinal)) = 1U;
  }
  // Only admitted integer control crosses this boundary. No optimizer or
  // parameter numerical payload is downloaded, inspected or reuploaded.
  Kokkos::deep_copy(execution_space, frozen, control);
  return frozen;
}
void record_private_allocation() {
  ++instrumentation().private_allocations;
  if (instrumentation().failure ==
          DevicePortFailurePoint::after_first_private_allocation &&
      instrumentation().private_allocations == 1U) {
    fail_injected("after first private allocation");
  }
}

void require_completion_control() {
  if (instrumentation().failure == DevicePortFailurePoint::before_completion) {
    fail_injected("before completion receipt");
  }
}

void require_runtime() {
  if (!Kokkos::is_initialized()) {
    throw OptimizerError(OptimizerErrorCode::runtime_failure,
                         "device runtime is not initialized");
  }
}

void require_successful_launch(std::string_view operation) {
  try {
    backend::detail::require_successful_launch(operation);
  } catch (const backend::DeviceError &error) {
    throw OptimizerError(OptimizerErrorCode::runtime_failure, error.what());
  }
}

[[nodiscard]] std::size_t native_extent(std::uint64_t extent,
                                        std::string_view role) {
  if (extent > std::numeric_limits<std::size_t>::max()) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         std::string(role) + " exceeds native size");
  }
  return static_cast<std::size_t>(extent);
}

[[nodiscard]] std::uint64_t
byte_count(const ::kamerton::configuration::TensorShape &shape,
           contracts::ElementDataType element_data_type) {
  const std::uint64_t elements = shape.checked_element_count();
  const std::uint64_t element_bytes =
      static_cast<std::uint64_t>(contracts::byte_count(element_data_type));
  if (elements > std::numeric_limits<std::uint64_t>::max() / element_bytes) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         "optimizer view byte count overflows unsigned-64");
  }
  return elements * element_bytes;
}
[[nodiscard]] OptimizerTensorView
owned_view(backend::DeviceFloatStorage storage,
           const ::kamerton::configuration::TensorShape &shape) {
  return make_owned_view(std::move(storage), shape,
                         contracts::ElementDataType::binary32);
}

[[nodiscard]] OptimizerTensorView
owned_view(DeviceByteStorage storage,
           const ::kamerton::configuration::TensorShape &shape) {
  return make_owned_view(std::move(storage), shape,
                         contracts::ElementDataType::unsigned8);
}

[[nodiscard]] backend::ConstDeviceFloatStorage
authenticated_float_storage(const OptimizerTensorView &view) {
  return authenticate_storage<backend::DeviceFloatStorage>(
      view, contracts::ElementDataType::binary32,
      {
          .foreign_owner = "optimizer fp32 view has a foreign storage owner",
          .descriptor_mismatch =
              "optimizer view descriptor does not authenticate its allocation",
      });
}

[[nodiscard]] ConstDeviceByteStorage
authenticated_byte_storage(const OptimizerTensorView &view) {
  return authenticate_storage<DeviceByteStorage>(
      view, contracts::ElementDataType::unsigned8,
      {
          .foreign_owner = "optimizer uint8 view has a foreign storage owner",
          .descriptor_mismatch =
              "optimizer uint8 descriptor does not authenticate its allocation",
      });
}

void require_transfer_purpose(StateTransferPurpose purpose) {
  if (purpose == StateTransferPurpose::ordinary_training) {
    throw OptimizerError(
        OptimizerErrorCode::runtime_failure,
        "ordinary optimizer execution cannot cross a host payload boundary");
  }
}

void require_clean_status_word(std::uint32_t host_status) {
  if ((host_status & 2U) != 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer state is outside its numeric domain");
  }
  if (host_status != 0U) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value,
                         "optimizer input or arithmetic is non-finite");
  }
}

void require_clean_status(const DeviceStatusStorage &status) {
  std::uint32_t host_status = 0U;
  Kokkos::deep_copy(host_status, status);
  require_clean_status_word(host_status);
}

[[nodiscard]] backend::DeviceFloatStorage
upload_reset_material(std::span<const float> values, std::string_view label) {
  return upload_reset_payload<backend::DeviceFloatStorage>(values, label);
}

[[nodiscard]] DeviceIndexStorage
upload_reset_indices(std::span<const std::uint64_t> values,
                     std::string_view label) {
  return upload_reset_payload<DeviceIndexStorage>(values, label);
}
[[nodiscard]] device_program::DeviceCohortLayout
device_layout(CohortLayout layout) {
  std::uint8_t kind = 0U;
  if (layout.kind == CohortIndexKind::row) {
    kind = 1U;
  } else if (layout.kind == CohortIndexKind::column) {
    kind = 2U;
  }
  return {.base = layout.base, .divisor = layout.divisor, .kind = kind};
}
void record_explicit_upload() {
  ++instrumentation().transfers.explicit_uploads;
}
void record_explicit_download() {
  ++instrumentation().transfers.explicit_downloads;
}
} // namespace device_adapter_internal

void set_device_port_failure_for_testing(
    DevicePortFailurePoint point) noexcept {
  instrumentation().failure = point;
  instrumentation().private_allocations = 0U;
}

void reset_device_port_instrumentation_for_testing() noexcept {
  instrumentation() = Instrumentation{};
}

DevicePortTransferCounts device_port_transfer_counts_for_testing() noexcept {
  return instrumentation().transfers;
}
} // namespace kamerton::kokkos::optimizer::detail
