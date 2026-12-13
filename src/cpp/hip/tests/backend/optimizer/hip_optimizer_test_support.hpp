#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/optimizer/device/device_port.hpp"
#include "../hip_device_test_support.hpp"
#include "doctest/doctest.h"
#include "kamerton/tensorpack/serialization.hpp"

/** Direct typed-port helpers for the cpp_hip optimizer device program tests. */
namespace kamerton::hip::backend::optimizer_test_support {

namespace port = optimizer::device_port;

[[nodiscard]] inline HipOptimizerDevicePort &optimizer_port() {
  return test_support::device_executor().optimizer_device_port();
}

template <typename Element>
[[nodiscard]] constexpr port::StorageElement storage_element() {
  static_assert(std::is_same_v<Element, float> ||
                std::is_same_v<Element, std::uint8_t>);
  return std::is_same_v<Element, float> ? port::StorageElement::binary32
                                        : port::StorageElement::unsigned8;
}

template <typename Element>
[[nodiscard]] port::DeviceView upload(std::span<const Element> values) {
  return optimizer_port().upload_authenticated_state_view(
      {.element = storage_element<Element>(), .element_count = values.size()},
      std::as_bytes(values));
}

template <typename Element, std::size_t Extent>
[[nodiscard]] port::DeviceView
upload(const std::array<Element, Extent> &values) {
  return upload(std::span<const Element>(values));
}

template <typename Element>
[[nodiscard]] port::DeviceView upload(const std::vector<Element> &values) {
  return upload(std::span<const Element>(values));
}

template <typename Element>
[[nodiscard]] std::vector<Element> download(const port::DeviceView &view) {
  const auto bytes = optimizer_port().download_explicit_state_view(
      view, port::TransferPurpose::diagnostic);
  return kamerton::tensorpack::serialization::decode_little_endian_elements<
      Element>(bytes);
}

[[nodiscard]] inline std::vector<std::uint32_t>
words(std::span<const float> values) {
  std::vector<std::uint32_t> result;
  result.reserve(values.size());
  for (const float value : values) {
    result.push_back(std::bit_cast<std::uint32_t>(value));
  }
  return result;
}

[[nodiscard]] inline std::vector<float>
floats(std::span<const std::uint32_t> values) {
  std::vector<float> result;
  result.reserve(values.size());
  for (const std::uint32_t value : values) {
    result.push_back(std::bit_cast<float>(value));
  }
  return result;
}

inline void require_words(std::span<const float> actual,
                          std::span<const std::uint32_t> expected,
                          std::string_view role) {
  CAPTURE(role);
  REQUIRE(actual.size() == expected.size());
  const auto actual_words = words(actual);
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CAPTURE(index);
    CHECK(actual_words[index] == expected[index]);
  }
}

inline void require_codes(std::span<const std::uint8_t> actual,
                          std::span<const std::uint8_t> expected,
                          std::string_view role) {
  CAPTURE(role);
  REQUIRE(actual.size() == expected.size());
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CAPTURE(index);
    CHECK(actual[index] == expected[index]);
  }
}

[[nodiscard]] inline port::ProgramReceipt
run(port::ProgramIdentity program, std::vector<port::DeviceView> inputs,
    const port::ProgramScalars &scalars, std::vector<port::ViewShape> outputs) {
  return optimizer_port().execute_optimizer_program(
      {.program = program,
       .inputs = std::move(inputs),
       .scalars = scalars,
       .outputs = std::move(outputs)});
}

[[nodiscard]] inline port::ViewShape binary32(std::uint64_t count) {
  return {.element = port::StorageElement::binary32, .element_count = count};
}

[[nodiscard]] inline port::ViewShape unsigned8(std::uint64_t count) {
  return {.element = port::StorageElement::unsigned8, .element_count = count};
}

} // namespace kamerton::hip::backend::optimizer_test_support
