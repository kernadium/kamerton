#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol::detail {

enum class JsonDocumentKind : std::uint8_t { protocol, strict_math_fixture };

/** Refuses before an opening bracket is consumed; shared by both entrypoints.
 */
inline void require_nesting_below_limit(std::size_t enclosing_containers) {
  constexpr std::size_t maximum_json_nesting_depth = 64U;
  if (enclosing_containers >= maximum_json_nesting_depth) {
    throw ProtocolError(ProtocolErrorCode::invalid_json_format,
                        "request JSON nesting exceeds the supported depth");
  }
}

/** Protected-fixture receipt-hash exception, never reachable for protocol
 * messages. Open-container member names are decoded and uniqueness-checked by
 * the cursor. */
template <typename Container>
[[nodiscard]] bool
is_strict_fixture_receipt_hash(const std::vector<Container> &open,
                               JsonDocumentKind kind) {
  constexpr std::array<std::string_view, 3U> path{
      "generator_receipt",
      "python_startup",
      "hash_kat",
  };
  if (kind != JsonDocumentKind::strict_math_fixture ||
      open.size() != path.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < path.size(); ++index) {
    const auto *object = std::get_if<JsonObject>(&open[index].value.storage);
    if (object == nullptr || object->names.empty() ||
        object->names.back() != path[index]) {
      return false;
    }
  }
  return true;
}

/** Preserve the exact signed token as text, without a binary64 conversion. */
[[nodiscard]] inline std::string
parse_strict_fixture_receipt_hash(std::string_view lexeme) {
  const auto *begin = std::to_address(lexeme.begin());
  const auto *expected_end = std::to_address(lexeme.end());
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(begin, expected_end, value);
  if (error != std::errc{} || end != expected_end) {
    throw ProtocolError(
        ProtocolErrorCode::invalid_json_format,
        "strict-math receipt hash must be a signed 64-bit integer");
  }
  return std::string(lexeme);
}

} // namespace kamerton::contracts::protocol::detail
