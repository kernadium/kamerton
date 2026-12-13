#pragma once

#include <stdexcept>

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol::detail {

/** A retained declaration/identity failure, not an engine outcome code.
 * Engines retain classification; ordinary JSON errors remain ProtocolError. */
class SelftestInventoryError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/** Authenticate and extract the existing four common declaration rows.
 * No filesystem, math, expected-answer regeneration or public result schema. */
[[nodiscard]] JsonValue::Array
declared_common_selftest_rows(std::span<const std::byte> bytes,
                              const ArtifactReference &inventory);

/** Encode retained declarations over the caller-owned complete route set.
 * The caller owns admission, denominator completeness and failure decisions.
 * This is a pure canonical representation, never a capability/runtime vote;
 * expected comparison descriptors remain opaque authenticated producer bytes.
 */
[[nodiscard]] std::vector<std::byte>
expand_selftest_inventory(std::span<const std::byte> bytes,
                          const ArtifactReference &inventory,
                          std::span<const JsonValue> routes);

} // namespace kamerton::contracts::protocol::detail
