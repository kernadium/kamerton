#include "kamerton/hip/engine/gradient_registry.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "engine_internal.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::engine {
namespace {

template <typename Element>
[[nodiscard]] std::vector<Element>
decode_finite_values(std::span<const std::byte> payload,
                     std::size_t expected_elements) {
  static_assert(std::is_same_v<Element, float> ||
                std::is_same_v<Element, dtypes::BFloat16>);
  constexpr bool binary32 = std::is_same_v<Element, float>;
  std::vector<Element> values;
  values.reserve(expected_elements);
  std::size_t offset = 0U;
  while (offset < payload.size()) {
    const auto bits = ::kamerton::tensorpack::serialization::read_unsigned(
        payload, offset, sizeof(Element));
    if constexpr (binary32) {
      const auto narrow = static_cast<std::uint32_t>(bits);
      dtypes::validate_finite(narrow, dtypes::Binary32Bits{});
      values.push_back(std::bit_cast<float>(narrow));
    } else {
      const auto narrow = static_cast<std::uint16_t>(bits);
      dtypes::validate_finite(narrow, dtypes::BFloat16Bits{});
      values.push_back(dtypes::BFloat16::from_bits(narrow));
    }
  }
  return values;
}

} // namespace

GradientRegistry load_gradient_state(const ParameterRegistry &parameters,
                                     const tensorpack::TensorPack &pack) {
  if (pack.records().size() != parameters.entries().size()) {
    throw EngineError(
        EngineErrorCode::gradient_inventory_mismatch,
        "gradient snapshot must cover the complete parameter registry");
  }
  std::vector<GradientRegistryEntry> entries;
  entries.reserve(parameters.entries().size());
  for (const auto &parameter : parameters.entries()) {
    const auto &record = tensorpack::require_binary32_tensor_record(
        pack, parameter.canonical_name(), parameter.shape().dimensions(), [] {
          return EngineError(EngineErrorCode::gradient_inventory_mismatch,
                             "gradient snapshot name, dtype or shape differs "
                             "from its parameter");
        });
    auto values = detail::decode_finite_record_values(
        record.payload(), record.payload().size() / sizeof(float),
        std::type_identity<float>{});
    entries.push_back(detail::GradientRegistryBuilder::entry(
        parameter.canonical_name(),
        dtypes::OwnedTensor<float>(std::move(values), parameter.shape())));
  }
  return detail::GradientRegistryBuilder::build(parameters, std::move(entries));
}

GradientRegistryEntry::GradientRegistryEntry(std::string canonical_name,
                                             dtypes::OwnedTensor<float> tensor)
    : canonical_name_(std::move(canonical_name)), tensor_(std::move(tensor)) {}

GradientRegistry::GradientRegistry(
    std::vector<GradientRegistryEntry> entries,
    ParameterGenerationIdentity source_parameter_generation_identity)
    : CanonicalEntryRegistryBase(std::move(entries)),
      source_parameter_generation_identity_(
          std::move(source_parameter_generation_identity)) {}

namespace detail {

std::vector<float>
decode_finite_record_values(std::span<const std::byte> payload,
                            std::size_t expected_elements,
                            std::type_identity<float> /*element_tag*/) {
  return decode_finite_values<float>(payload, expected_elements);
}

std::vector<dtypes::BFloat16> decode_finite_record_values(
    std::span<const std::byte> payload, std::size_t expected_elements,
    std::type_identity<dtypes::BFloat16> /*element_tag*/) {
  return decode_finite_values<dtypes::BFloat16>(payload, expected_elements);
}

GradientRegistry
GradientRegistryBuilder::build(const ParameterRegistry &parameters,
                               std::vector<GradientRegistryEntry> entries) {
  if (entries.size() != parameters.entries().size()) {
    throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                      "gradient count differs from the parameter registry");
  }
  for (std::size_t index = 0U; index < entries.size(); ++index) {
    const ParameterRegistryEntry &parameter = parameters.entries()[index];
    if (entries[index].canonical_name() != parameter.canonical_name() ||
        entries[index].tensor().shape() != parameter.shape()) {
      throw EngineError(
          EngineErrorCode::gradient_inventory_mismatch,
          "gradient order, name, or shape differs from the parameter registry");
    }
  }
  return GradientRegistry(
      std::move(entries),
      ParameterGenerationIdentity(parameters.generation_identity().value()));
}

GradientRegistryEntry
GradientRegistryBuilder::entry(std::string canonical_name,
                               dtypes::OwnedTensor<float> tensor) {
  return GradientRegistryEntry(std::move(canonical_name), std::move(tensor));
}

} // namespace detail
} // namespace kamerton::hip::engine
