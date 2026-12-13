#include "activation_cache_internal.hpp"

#include <bit>
#include <cmath>
#include <type_traits>

#include "../../backend/compute_element.hpp"
#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../state/state_internal.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::engine::detail {
namespace wire = ::kamerton::tensorpack::serialization;
namespace {

template <backend::DeviceComputeElement Element>
std::vector<Element> decoded_storage(const tensorpack::TensorRecord &record) {
  std::vector<Element> values;
  values.reserve(record.payload().size() / sizeof(Element));
  std::size_t offset = 0U;
  while (offset < record.payload().size()) {
    const auto bits =
        wire::read_unsigned(record.payload(), offset, sizeof(Element));
    const Element value = [&] {
      if constexpr (std::is_same_v<Element, float>) {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits));
      } else {
        return std::bit_cast<backend::DeviceBFloat16>(
            static_cast<std::uint16_t>(bits));
      }
    }();
    if (!std::isfinite(backend::detail::compute_value(value))) {
      throw backend::DeviceError(
          backend::DeviceErrorCode::non_finite,
          "activation cache contains a nonfinite stored value");
    }
    values.push_back(value);
  }
  return values;
}

std::vector<std::byte>
expected_compute_parameter(const ParameterRegistryEntry &parameter,
                           contracts::ElementDataType dtype) {
  if (dtype == contracts::ElementDataType::binary32) {
    return ::kamerton::tensorpack::encode_checked_binary32_payload(
        capture_view(parameter.view()), [] {
          return EngineError(
              EngineErrorCode::resource_budget_overflow,
              "engine-state payload extent overflowed native size");
        });
  }
  const auto source = capture_view(parameter.view());
  std::vector<std::byte> bytes(state_internal::native_extent(
      state_internal::checked_multiply(source.size(),
                                       sizeof(backend::DeviceBFloat16)),
      "BF16 compute parameter payload"));
  std::size_t offset = 0U;
  for (const float value : source) {
    const auto widened =
        std::bit_cast<std::uint64_t>(static_cast<double>(value));
    const auto bits = ::kamerton::dtypes::convert_scalar(
        widened, ::kamerton::dtypes::BFloat16Bits{});
    if (!std::isfinite(backend::detail::compute_value(
            std::bit_cast<backend::DeviceBFloat16>(bits)))) {
      throw backend::DeviceError(
          backend::DeviceErrorCode::non_finite,
          "source parameter overflows its BF16 compute store");
    }
    wire::write_unsigned(bytes, offset, bits, sizeof(bits));
  }
  return bytes;
}

void require_compute_parameter(const InitializedEngine &engine,
                               const tensorpack::TensorRecord &record) {
  const auto *parameter = engine.parameter_registry().find(
      std::string_view(record.name())
          .substr(std::string_view("parameters.").size()));
  if (parameter == nullptr ||
      !std::ranges::equal(
          expected_compute_parameter(*parameter, record.element_data_type()),
          record.payload())) {
    throw EngineError(
        EngineErrorCode::parameter_fingerprint_mismatch,
        "cache compute parameter differs from authenticated source");
  }
}

template <backend::DeviceComputeElement Element>
backend::DeviceStorage<Element>
uploaded_storage(std::string_view name, const std::vector<Element> &decoded) {
  return backend::detail::upload_host_storage<backend::DeviceStorage<Element>>(
      decoded, "activation_snapshot." + std::string(name));
}

} // namespace

std::vector<CacheDecodedValues>
decode_cache_values(const InitializedEngine &engine,
                    const tensorpack::TensorPack &pack,
                    std::span<const CacheTensorSpec> inventory) {
  if (inventory.size() != pack.records().size()) {
    throw EngineError(
        EngineErrorCode::tensorpack_refused,
        "activation cache does not have its complete retained inventory");
  }
  std::vector<CacheDecodedValues> decoded;
  decoded.reserve(inventory.size());
  for (const auto &spec : inventory) {
    const auto *record = pack.find(spec.name);
    if (record == nullptr || record->element_data_type() != spec.dtype ||
        !std::ranges::equal(record->shape(), spec.shape.dimensions())) {
      throw EngineError(EngineErrorCode::tensorpack_refused,
                        "activation cache name, dtype or shape differs from "
                        "its resolved route");
    }
    decoded.push_back(
        spec.dtype == contracts::ElementDataType::binary32
            ? CacheDecodedValues(decoded_storage<float>(*record))
            : CacheDecodedValues(
                  decoded_storage<backend::DeviceBFloat16>(*record)));
    if (spec.name.starts_with("parameters.")) {
      require_compute_parameter(engine, *record);
    }
  }
  return decoded;
}

CacheStorage
upload_cache_values(std::span<const CacheTensorSpec> inventory,
                    const std::vector<CacheDecodedValues> &decoded) {
  CacheStorage storage;
  for (std::size_t index = 0U; index < inventory.size(); ++index) {
    std::visit(
        [&](const auto &values) {
          storage.emplace(inventory[index].name,
                          uploaded_storage(inventory[index].name, values));
        },
        decoded[index]);
  }
  return storage;
}

} // namespace kamerton::kokkos::engine::detail
