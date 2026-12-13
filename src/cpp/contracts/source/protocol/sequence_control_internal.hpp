#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol::detail {

inline constexpr std::string_view tensorpack_contract_id =
    "kamerton:tensorpack:1.0";
inline constexpr std::string_view tensorpack_media_type =
    "application/vnd.kamerton.tensorpack.v1";

[[noreturn]] inline void refuse_sequence(std::string_view message) {
  throw ProtocolError(ProtocolErrorCode::invalid_request_schema, message);
}

struct OrdinalMessages final {
  std::string_view length_error;
  std::string_view digits_error;
};

[[nodiscard]] inline std::uint32_t
parse_canonical_ordinal(std::string_view digits,
                        const OrdinalMessages &messages) {
  std::uint32_t value{};
  const char *const digits_end = std::to_address(digits.end());
  const auto [end, error] =
      std::from_chars(std::to_address(digits.begin()), digits_end, value);
  if (digits.empty() || error != std::errc{} || end != digits_end) {
    refuse_sequence(messages.digits_error);
  }
  return value;
}

[[nodiscard]] inline std::uint32_t
parse_eight_digit_ordinal(std::string_view digits,
                          const OrdinalMessages &messages) {
  if (digits.size() != 8U || !std::ranges::all_of(digits, [](char value) {
        return value >= '0' && value <= '9';
      })) {
    refuse_sequence(messages.length_error);
  }
  return parse_canonical_ordinal(digits, messages);
}

struct SequenceCountSpec final {
  std::string_view label;
  std::string_view schema;
  std::string_view count_field;
  std::uint32_t minimum;
  std::uint32_t maximum;
  std::string_view schema_error;
  std::string_view digits_error;
  std::string_view range_error;
};

[[nodiscard]] inline std::uint32_t
parse_canonical_sequence_count(std::span<const std::byte> control,
                               const SequenceCountSpec &spec) {
  try {
    const auto value = parse_protocol_json(control);
    const auto &object = require_object(value, spec.label);
    const std::array<std::string_view, 2U> fields{"schema", spec.count_field};
    require_exact_fields(object, fields, spec.label);
    const auto *number = std::get_if<JsonNumber>(
        &required(object, spec.count_field, spec.label).storage);
    if (require_string(required(object, "schema", spec.label), "schema") !=
            spec.schema ||
        number == nullptr) {
      refuse_sequence(spec.schema_error);
    }
    const auto count = parse_canonical_ordinal(
        number->lexeme,
        {.length_error = {}, .digits_error = spec.digits_error});
    if (count < spec.minimum || count > spec.maximum ||
        canonicalize_protocol_json(value) !=
            std::vector<std::byte>(control.begin(), control.end())) {
      refuse_sequence(spec.range_error);
    }
    return count;
  } catch (const ProtocolError &error) {
    // The authenticated control is request configuration, not a persisted
    // TensorPack. Every malformed content form has the same usage identity.
    throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                        error.what());
  }
}

} // namespace kamerton::contracts::protocol::detail
