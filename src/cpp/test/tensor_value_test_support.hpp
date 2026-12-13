#pragma once

#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace kamerton::test {
namespace detail {

[[nodiscard]] inline std::uint32_t binary32_word(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

[[nodiscard]] inline std::uint32_t binary32_word(std::uint32_t value) {
  return value;
}

template <typename ExpectedElement>
void require_binary32_words(std::span<const float> actual,
                            std::span<const ExpectedElement> expected) {
  REQUIRE(actual.size() == expected.size());
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CAPTURE(index);
    CHECK(binary32_word(actual[index]) == binary32_word(expected[index]));
  }
}

} // namespace detail

/** Checking-only bit equality. No tolerance or expected value is produced. */
inline void require_exact_binary32_values(std::span<const float> actual,
                                          std::span<const float> expected) {
  detail::require_binary32_words(actual, expected);
}

inline void
require_exact_binary32_words(std::span<const float> actual,
                             std::span<const std::uint32_t> expected) {
  detail::require_binary32_words(actual, expected);
}

/** Concept checking that TensorView::admit rejects temporary storage. */
template <typename View, typename Storage, typename Descriptor>
concept AdmitsTemporaryTensorView =
    requires(Storage &&storage, Descriptor descriptor) {
      View::admit(static_cast<Storage &&>(storage), descriptor);
    };

/** Concept checking that TensorView::contiguous rejects temporary storage. */
template <typename View, typename Storage, typename Shape>
concept MakesTemporaryContiguousTensorView =
    requires(Storage &&storage, const Shape &shape) {
      View::contiguous(static_cast<Storage &&>(storage), shape);
    };

/** One scalar conversion vector parsed from the shared KAT JSON. */
struct ConversionVector final {
  std::string case_id;
  std::string expected_bits;
  std::string source_bits;
};

/** Parses an unsigned hexadecimal string into a 64-bit integer. */
[[nodiscard]] inline std::uint64_t parse_hexadecimal(std::string_view value) {
  std::uint64_t result = 0U;
  const char *const value_end = value.end();
  const auto [end, error] =
      std::from_chars(value.begin(), value_end, result, 16);
  if (error != std::errc{} || end != value_end) {
    throw std::runtime_error("invalid hexadecimal fixture value");
  }
  return result;
}

/** Reads the shared SCALAR_CONVERSION KAT asset bytes from the repo root. */
[[nodiscard]] inline std::string read_conversion_asset() {
  const std::string path =
      "spec/assets/conversion-kat/scalar-conversion-kat.v1.json";
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open shared conversion KAT asset");
  }
  return {std::istreambuf_iterator<char>(stream),
          std::istreambuf_iterator<char>()};
}

/** Extracts a string field value from a flat JSON object slice. */
[[nodiscard]] inline std::string field(std::string_view object,
                                       std::string_view field_name) {
  const std::string needle = "\"" + std::string(field_name) + "\":\"";
  const std::size_t start = object.find(needle);
  if (start == std::string_view::npos) {
    throw std::runtime_error("missing fixture field: " +
                             std::string(field_name));
  }
  const std::size_t value_start = start + needle.size();
  const std::size_t end = object.find('"', value_start);
  if (end == std::string_view::npos) {
    throw std::runtime_error("unterminated fixture field: " +
                             std::string(field_name));
  }
  return std::string(object.substr(value_start, end - value_start));
}

namespace detail {

template <typename Callback>
inline void for_each_json_object_with_marker(std::string_view asset,
                                             std::string_view marker,
                                             std::string_view error_message,
                                             Callback &&on_object) {
  std::size_t position = 0U;
  while ((position = asset.find(marker, position)) != std::string_view::npos) {
    const std::size_t object_start = asset.rfind('{', position);
    const std::size_t object_end = asset.find('}', position);
    if (object_start == std::string_view::npos ||
        object_end == std::string_view::npos) {
      throw std::runtime_error(std::string(error_message));
    }
    on_object(asset.substr(object_start, object_end - object_start + 1U));
    position = object_end + 1U;
  }
}

} // namespace detail

/** Returns scalar conversion KAT vectors matching the destination hex width. */
[[nodiscard]] inline std::vector<ConversionVector>
conversion_vectors(std::string_view asset, std::size_t expected_width) {
  std::vector<ConversionVector> result;
  detail::for_each_json_object_with_marker(
      asset, "\"expected_destination_bits\":\"",
      "malformed conversion vector object", [&](std::string_view object) {
        ConversionVector vector{
            .case_id = field(object, "case_id"),
            .expected_bits = field(object, "expected_destination_bits"),
            .source_bits = field(object, "source_bits"),
        };
        if (vector.expected_bits.size() == expected_width) {
          result.push_back(std::move(vector));
        }
      });
  return result;
}

/** One scalar-conversion double-rounding witness parsed from the KAT JSON. */
struct DoubleRoundingWitness final {
  std::string case_id;
  std::uint64_t source_bits;
  std::uint16_t expected_direct_bits;
  std::uint16_t expected_via_binary32_bits;
};

/** Validated scalar conversion KAT vectors partitioned by destination width. */
struct ScalarConversionAsset final {
  std::string raw_json;
  std::vector<ConversionVector> binary32_vectors;
  std::vector<ConversionVector> bfloat16_vectors;
};

/** Reads and parses the shared SCALAR_CONVERSION KAT asset vectors. */
[[nodiscard]] inline ScalarConversionAsset read_scalar_conversion_asset() {
  std::string raw = read_conversion_asset();
  if (raw.find("\"contract_id\":\"kamerton:scalar_conversion_kat:1.0\"") ==
      std::string::npos) {
    throw std::runtime_error("unexpected conversion asset identity");
  }
  std::vector<ConversionVector> binary32 = conversion_vectors(raw, 8U);
  std::vector<ConversionVector> bfloat16 = conversion_vectors(raw, 4U);
  if (binary32.size() != 15U) {
    throw std::runtime_error("binary32 KAT row count mismatch");
  }
  if (bfloat16.size() != 14U) {
    throw std::runtime_error("bfloat16 KAT row count mismatch");
  }
  return {
      .raw_json = std::move(raw),
      .binary32_vectors = std::move(binary32),
      .bfloat16_vectors = std::move(bfloat16),
  };
}

/** Dispatches parsed scalar-conversion KAT vectors against a target callback.
 */
template <typename Bits, typename Converter, typename CaseRunner>
void visit_conversion_vectors(std::span<const ConversionVector> vectors,
                              Bits overflow_mask, Converter &&convert,
                              CaseRunner &&run_case) {
  for (const ConversionVector &vector : vectors) {
    const auto expected =
        static_cast<Bits>(parse_hexadecimal(vector.expected_bits));
    const std::uint64_t source = parse_hexadecimal(vector.source_bits);
    run_case(vector.case_id, (expected & overflow_mask) == overflow_mask,
             expected, [&convert, source] { return convert(source); });
  }
}

/** Extracts the double-rounding witnesses from the scalar conversion KAT. */
[[nodiscard]] inline std::vector<DoubleRoundingWitness>
double_rounding_witnesses(std::string_view asset) {
  std::vector<DoubleRoundingWitness> result;
  detail::for_each_json_object_with_marker(
      asset, "\"direct_destination_bits\":\"",
      "malformed double-rounding witness", [&](std::string_view object) {
        result.push_back({
            .case_id = field(object, "case_id"),
            .source_bits = parse_hexadecimal(field(object, "source_bits")),
            .expected_direct_bits = static_cast<std::uint16_t>(
                parse_hexadecimal(field(object, "direct_destination_bits"))),
            .expected_via_binary32_bits = static_cast<std::uint16_t>(
                parse_hexadecimal(field(object, "via_fp32_destination_bits"))),
        });
      });
  if (result.size() != 3U) {
    throw std::runtime_error("double-rounding witness count mismatch");
  }
  return result;
}

/** Rounds binary32 bits to bfloat16 bits using round-to-nearest-even. */
[[nodiscard]] inline std::uint16_t
binary32_to_bfloat16_bits(std::uint32_t source_bits) {
  const std::uint32_t exponent = source_bits & 0x7f80'0000U;
  const std::uint32_t fraction = source_bits & 0x007f'ffffU;
  if (exponent == 0x7f80'0000U && fraction != 0U) {
    return static_cast<std::uint16_t>(((source_bits >> 16U) & 0x8000U) |
                                      0x7fc0U);
  }
  std::uint32_t upper = source_bits >> 16U;
  const std::uint32_t lower = source_bits & 0xffffU;
  if (lower > 0x8000U || (lower == 0x8000U && (upper & 1U) != 0U)) {
    ++upper;
  }
  return static_cast<std::uint16_t>(upper & 0xffffU);
}

/** Official Random123 Philox4x32-10 known-answer test vector parameterized by
 * Block. */
template <typename Block> struct PhiloxKatVector final {
  std::string_view case_id;
  Block counter;
  std::uint32_t key_low;
  std::uint32_t key_high;
  Block expected;
};

/** Returns the three published Random123 Philox4x32-10 known-answer vectors. */
template <typename Block>
[[nodiscard]] constexpr std::array<PhiloxKatVector<Block>, 3U>
official_philox_kat_vectors() {
  return {{
      {
          .case_id = "zero-counter-zero-key",
          .counter = {0U, 0U, 0U, 0U},
          .key_low = 0U,
          .key_high = 0U,
          .expected = {0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U},
      },
      {
          .case_id = "maximum-counter-maximum-key",
          .counter = {0xffff'ffffU, 0xffff'ffffU, 0xffff'ffffU, 0xffff'ffffU},
          .key_low = 0xffff'ffffU,
          .key_high = 0xffff'ffffU,
          .expected = {0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU},
      },
      {
          .case_id = "random123-published-pattern",
          .counter = {0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U},
          .key_low = 0xa4093822U,
          .key_high = 0x299f31d0U,
          .expected = {0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U},
      },
  }};
}

} // namespace kamerton::test
