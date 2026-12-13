#pragma once

#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/doctest/error_support.hpp"
#include "../../../test/tensor_layout_test_support.hpp"
#include "../../../test/tensor_value_test_support.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

// compile_target: every Kokkos device test compiles only against the release
// that src/cpp/kokkos/CMakeLists.txt pins (find_package(Kokkos 5.3.1 EXACT)).
// A different Kokkos release changes this pin and the CMake pin together.
static_assert(KOKKOS_VERSION == 50301);

namespace kamerton::kokkos::backend::test_support {

template <typename Value>
concept DeviceUploadElement =
    DeviceComputeElement<Value> || std::same_as<Value, std::uint16_t>;

template <DeviceUploadElement Value>
using uploaded_element_t =
    std::conditional_t<std::same_as<Value, std::uint16_t>, DeviceBFloat16,
                       Value>;

template <DeviceComputeElement Element>
using downloaded_element_t =
    std::conditional_t<std::same_as<Element, DeviceBFloat16>, std::uint16_t,
                       Element>;

template <typename StorageElement, std::ranges::contiguous_range Values>
[[nodiscard]] inline Kokkos::View<StorageElement *, DeviceMemorySpace>
upload_raw(const Values &values, std::string_view label) {
  using Source = std::ranges::range_value_t<Values>;
  const std::span<const Source> input(values);
  Kokkos::View<StorageElement *, DeviceMemorySpace> device_storage(
      std::string(label), input.size());
  auto host_mirror = Kokkos::create_mirror_view(device_storage);
  for (std::size_t index = 0U; index < input.size(); ++index) {
    if constexpr (std::same_as<Source, std::uint16_t> &&
                  std::same_as<StorageElement, DeviceBFloat16>) {
      host_mirror(index) = std::bit_cast<DeviceBFloat16>(input[index]);
    } else {
      host_mirror(index) = input[index];
    }
  }
  Kokkos::deep_copy(device_storage, host_mirror);
  return device_storage;
}

template <typename Storage>
[[nodiscard]] inline std::vector<typename Storage::non_const_value_type>
download_raw(const Storage &device_storage) {
  using Value = typename Storage::non_const_value_type;
  const auto host_mirror =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device_storage);
  std::vector<Value> values(host_mirror.extent(0));
  for (std::size_t index = 0U; index < values.size(); ++index) {
    values[index] = host_mirror(index);
  }
  return values;
}

template <std::ranges::contiguous_range Values>
  requires DeviceUploadElement<std::ranges::range_value_t<Values>>
[[nodiscard]] inline auto upload(const Values &values, std::string_view label) {
  using Element = uploaded_element_t<std::ranges::range_value_t<Values>>;
  return upload_raw<Element>(values, label);
}

template <DeviceComputeElement Element>
[[nodiscard]] inline std::vector<downloaded_element_t<Element>>
download(const DeviceStorage<Element> &device_storage) {
  if constexpr (std::same_as<Element, DeviceBFloat16>) {
    const auto raw = download_raw(device_storage);
    std::vector<std::uint16_t> bits(raw.size());
    for (std::size_t index = 0U; index < raw.size(); ++index) {
      bits[index] = std::bit_cast<std::uint16_t>(raw[index]);
    }
    return bits;
  } else {
    return download_raw(device_storage);
  }
}

template <std::size_t Rank, DeviceComputeElement Element>
[[nodiscard]] contracts::TensorViewDescriptor
descriptor(const DeviceStorage<Element> &storage,
           const std::array<std::uint64_t, Rank> &dimensions,
           const std::array<std::uint64_t, Rank> &strides, std::uint64_t offset,
           const std::array<std::uint8_t, Rank> &axis_order,
           const contracts::NormalizedLayoutTransform &transform,
           contracts::ElementDataType data_type =
               std::is_same_v<Element, float>
                   ? contracts::ElementDataType::binary32
                   : contracts::ElementDataType::bfloat16) {
  return contracts::TensorViewDescriptor(
      ::kamerton::configuration::TensorShape(dimensions), strides, offset,
      storage.extent(0), contracts::StorageIdentity::for_owner(storage),
      axis_order, transform, data_type);
}

template <std::size_t Rank, typename Storage>
[[nodiscard]] contracts::TensorViewDescriptor contiguous_descriptor(
    const Storage &storage, const std::array<std::uint64_t, Rank> &dimensions,
    contracts::ElementDataType data_type =
        std::is_same_v<typename Storage::non_const_value_type, float>
            ? contracts::ElementDataType::binary32
            : (std::is_same_v<typename Storage::non_const_value_type,
                              std::uint32_t>
                   ? contracts::ElementDataType::unsigned32
                   : contracts::ElementDataType::bfloat16)) {
  return contracts::TensorViewDescriptor::contiguous(
      ::kamerton::configuration::TensorShape(dimensions), storage.extent(0),
      contracts::StorageIdentity::for_owner(storage), data_type);
}

/** Nonlogical padding must retain its original NaN words after execution. */
inline void require_unchanged_nonlogical_sentinels(
    const DeviceFloatStorage &offset_storage,
    const DeviceFloatStorage &strided_storage, std::string_view role) {
  CAPTURE(role);
  CHECK(std::bit_cast<std::uint32_t>(download(offset_storage).front()) ==
        0x7fc0'0001U);
  CHECK(std::bit_cast<std::uint32_t>(download(strided_storage)[1U]) ==
        0x7fc0'0001U);
}

/** Retained cache borrows the exact source storage and complete descriptor. */
inline void require_exact_cache(const DeviceTensorView &cache,
                                const DeviceTensorView &source) {
  const auto &cached_descriptor = cache.descriptor();
  const auto &source_descriptor = source.descriptor();
  CHECK(cache.storage().data() == source.storage().data());
  CHECK(cached_descriptor.shape() == source_descriptor.shape());
  CHECK(std::ranges::equal(cached_descriptor.strides_elements(),
                           source_descriptor.strides_elements()));
  CHECK(cached_descriptor.storage_offset_elements() ==
        source_descriptor.storage_offset_elements());
  CHECK(cached_descriptor.storage_extent_elements() ==
        source_descriptor.storage_extent_elements());
  CHECK(cached_descriptor.storage_identity() ==
        source_descriptor.storage_identity());
  CHECK(std::ranges::equal(cached_descriptor.axis_order(),
                           source_descriptor.axis_order()));
  CHECK(cached_descriptor.transform() == source_descriptor.transform());
  CHECK(cached_descriptor.element_data_type() ==
        source_descriptor.element_data_type());
  CHECK(cached_descriptor.view_class() == source_descriptor.view_class());
}

inline void require_exact_values(std::span<const float> actual,
                                 std::span<const float> expected) {
  kamerton::test::require_exact_binary32_values(actual, expected);
}

// All execution operation fixtures share these physical-route guarantees; only
// the numeric and reduction identities depend on the operation under test.
inline void require_route(const DeviceRouteEvidence &route,
                          std::string_view numeric_route,
                          std::string_view reduction_route) {
#ifdef KOKKOS_ENABLE_HIP
  CHECK(route.runtime_architecture.starts_with("gfx1151"));
#elifdef KOKKOS_ENABLE_OPENMP
  CHECK(route.runtime_architecture == "openmp_cpu");
#endif
  CHECK(route.provider_id == "project_owned_kokkos");
  CHECK(route.numeric_route == numeric_route);
  CHECK(route.reduction_route == reduction_route);
  CHECK(route.contraction_policy == KAMERTON_FP_CONTRACT);
  CHECK(route.nonfinite_status_route ==
        "device_uint32_atomic_or_persistent_nonfinite_status");
  CHECK(route.layout_materialization_count == 0U);
}

inline void require_library_route(const DeviceRouteEvidence &route,
                                  std::string_view numeric_route,
                                  std::string_view reduction_route) {
#ifdef KOKKOS_ENABLE_HIP
  CHECK(route.runtime_architecture.starts_with("gfx1151"));
  CHECK(route.provider_id == "kokkos_kernels_rocblas");
#elifdef KOKKOS_ENABLE_OPENMP
  CHECK(route.runtime_architecture == "openmp_cpu");
  CHECK(route.provider_id == "kokkos_kernels_host_blas");
#endif
  CHECK(route.numeric_route == numeric_route);
  CHECK(route.reduction_route == reduction_route);
  CHECK(route.contraction_policy == "library_defined");
  CHECK(route.nonfinite_status_route ==
        "device_uint32_atomic_or_persistent_nonfinite_status");
  CHECK(route.layout_materialization_count == 0U);
}

template <typename Operation>
void require_error(Operation &&operation, DeviceErrorCode expected,
                   std::string_view expected_message = {}) {
  ::kamerton::test::require_doctest_error_code<DeviceError>(
      std::forward<Operation>(operation), expected,
      "execution Kokkos route did not return the expected typed refusal",
      [expected_message](const DeviceError &error) {
        if (!expected_message.empty()) {
          CHECK(std::string_view(error.what()) == expected_message);
        }
      });
}

using kamerton::test::nonlogical_nan;
using kamerton::test::nonlogical_nan_bits;

template <DeviceComputeElement Element>
[[nodiscard]] constexpr contracts::ElementDataType
device_element_data_type() noexcept {
  if constexpr (std::same_as<Element, float>) {
    return contracts::ElementDataType::binary32;
  } else {
    return contracts::ElementDataType::bfloat16;
  }
}

template <DeviceComputeElement Element>
[[nodiscard]] inline contracts::TensorViewDescriptor
matrix_layout_descriptor(const DeviceStorage<Element> &storage,
                         std::uint64_t rows, std::uint64_t columns,
                         contracts::TensorViewClass layout_class) {
  return kamerton::test::matrix_layout_descriptor(
      rows, columns, static_cast<std::uint64_t>(storage.extent(0)),
      contracts::StorageIdentity::for_owner(storage),
      device_element_data_type<Element>(), layout_class);
}

template <DeviceComputeElement Element>
[[nodiscard]] inline contracts::TensorViewDescriptor
vector_layout_descriptor(const DeviceStorage<Element> &storage,
                         std::uint64_t length,
                         contracts::TensorViewClass layout_class) {
  return kamerton::test::vector_layout_descriptor(
      length, static_cast<std::uint64_t>(storage.extent(0)),
      contracts::StorageIdentity::for_owner(storage),
      device_element_data_type<Element>(), layout_class);
}

template <DeviceComputeElement Element>
[[nodiscard]] inline contracts::TensorViewDescriptor
offset_scalar_descriptor(const DeviceStorage<Element> &storage) {
  const std::array<std::uint64_t, 0U> empty_extents{};
  const std::array<std::uint8_t, 0U> empty_axes{};
  return descriptor(storage, empty_extents, empty_extents, 1U, empty_axes,
                    contracts::NormalizedLayoutTransform::identity(0U));
}

template <std::size_t Rank, DeviceComputeElement Element>
[[nodiscard]] inline BasicDeviceTensorView<Element>
contiguous_view(const DeviceStorage<Element> &storage,
                const std::array<std::uint64_t, Rank> &dimensions) {
  return BasicDeviceTensorView<Element>(
      storage, contiguous_descriptor(storage, dimensions));
}

template <DeviceComputeElement Element>
[[nodiscard]] inline BasicDeviceTensorView<Element>
scalar_view(const DeviceStorage<Element> &storage) {
  return contiguous_view(storage, std::array<std::uint64_t, 0U>{});
}

template <DeviceComputeElement Element>
[[nodiscard]] inline BasicDeviceTensorView<Element>
vector_view(const DeviceStorage<Element> &storage, std::uint64_t length) {
  return contiguous_view(storage, std::array<std::uint64_t, 1U>{length});
}

template <DeviceComputeElement Element>
[[nodiscard]] inline BasicDeviceTensorView<Element>
matrix_view(const DeviceStorage<Element> &storage, std::uint64_t rows,
            std::uint64_t columns) {
  return contiguous_view(storage, std::array<std::uint64_t, 2U>{rows, columns});
}

template <typename Storage, typename View> struct UploadedStorageView final {
  Storage storage;
  View view;

  template <typename Values, typename Upload, typename MakeView>
  UploadedStorageView(const Values &values, std::string_view label,
                      Upload &&upload_values, MakeView &&make_view)
      : storage(upload_values(values, label)), view(make_view(storage)) {}

  UploadedStorageView(const UploadedStorageView &) = delete;
  UploadedStorageView &operator=(const UploadedStorageView &) = delete;
  UploadedStorageView(UploadedStorageView &&) = delete;
  UploadedStorageView &operator=(UploadedStorageView &&) = delete;
};

template <DeviceComputeElement Element>
using UploadedView =
    UploadedStorageView<DeviceStorage<Element>, BasicDeviceTensorView<Element>>;

template <std::size_t Rank, std::ranges::contiguous_range Values>
  requires DeviceUploadElement<std::ranges::range_value_t<Values>>
[[nodiscard]] inline UploadedView<
    uploaded_element_t<std::ranges::range_value_t<Values>>>
uploaded_tensor(const Values &values,
                const std::array<std::uint64_t, Rank> &dimensions,
                std::string_view label) {
  using Element = uploaded_element_t<std::ranges::range_value_t<Values>>;
  return UploadedView<Element>(
      values, label,
      [](const auto &source, std::string_view name) {
        return upload(source, name);
      },
      [&](const auto &owner) { return contiguous_view(owner, dimensions); });
}

template <std::ranges::contiguous_range Values>
  requires DeviceUploadElement<std::ranges::range_value_t<Values>>
[[nodiscard]] inline UploadedView<
    uploaded_element_t<std::ranges::range_value_t<Values>>>
uploaded_scalar(const Values &values, std::string_view label) {
  return uploaded_tensor(values, std::array<std::uint64_t, 0U>{}, label);
}

[[nodiscard]] inline UploadedView<float>
uploaded_scalar(float value, std::string_view label) {
  return uploaded_scalar(std::array<float, 1U>{value}, label);
}

struct OffsetScalarView final {
  DeviceFloatStorage storage;
  DeviceTensorView view;

  OffsetScalarView(float value, std::string_view label)
      : storage(upload(std::array<float, 2U>{nonlogical_nan(), value}, label)),
        view(storage, offset_scalar_descriptor(storage)) {}
  OffsetScalarView(const OffsetScalarView &) = delete;
  OffsetScalarView &operator=(const OffsetScalarView &) = delete;
  OffsetScalarView(OffsetScalarView &&) = delete;
  OffsetScalarView &operator=(OffsetScalarView &&) = delete;
};

template <std::ranges::contiguous_range Values>
  requires DeviceUploadElement<std::ranges::range_value_t<Values>>
[[nodiscard]] inline UploadedView<
    uploaded_element_t<std::ranges::range_value_t<Values>>>
uploaded_matrix(const Values &values, std::uint64_t rows, std::uint64_t columns,
                std::string_view label) {
  return uploaded_tensor(values, std::array<std::uint64_t, 2U>{rows, columns},
                         label);
}

[[nodiscard]] inline UploadedView<float>
uploaded_matrix(std::initializer_list<float> values, std::uint64_t rows,
                std::uint64_t columns, std::string_view label) {
  return uploaded_matrix(std::span<const float>{values}, rows, columns, label);
}

template <std::ranges::contiguous_range Values>
  requires DeviceUploadElement<std::ranges::range_value_t<Values>>
[[nodiscard]] inline UploadedView<
    uploaded_element_t<std::ranges::range_value_t<Values>>>
uploaded_vector(const Values &values, std::uint64_t length,
                std::string_view label) {
  return uploaded_tensor(values, std::array<std::uint64_t, 1U>{length}, label);
}

[[nodiscard]] inline UploadedView<float>
uploaded_vector(std::initializer_list<float> values, std::string_view label) {
  return uploaded_vector(std::span<const float>{values},
                         static_cast<std::uint64_t>(values.size()), label);
}

[[nodiscard]] inline std::uint32_t
scalar_bits(const DeviceFloatStorage &storage) {
  const auto values = download(storage);
  REQUIRE(values.size() == 1U);
  return std::bit_cast<std::uint32_t>(values.front());
}

template <DeviceComputeElement Element>
inline void require_repeated_values(
    const DeviceStorage<Element> &first, const DeviceStorage<Element> &second,
    std::type_identity_t<std::span<const downloaded_element_t<Element>>>
        expected) {
  const auto first_values = download(first);
  const auto second_values = download(second);
  if constexpr (std::same_as<Element, float>) {
    require_exact_values(first_values, expected);
    require_exact_values(second_values, expected);
    require_exact_values(first_values, second_values);
  } else {
    CHECK(first_values.size() == expected.size());
    CHECK(std::ranges::equal(first_values, expected));
    CHECK(first_values == second_values);
  }
  CHECK(first.data() != second.data());
}

} // namespace kamerton::kokkos::backend::test_support
