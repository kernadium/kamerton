#pragma once

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol {

/** Relocation-independent wire identity; it deliberately carries no path. */
struct ContentIdentity final {
  std::string name;
  std::string contract_id;
  std::string media_type;
  std::string byte_count;
  std::string sha256;

  friend bool operator==(const ContentIdentity &,
                         const ContentIdentity &) = default;
};

[[nodiscard]] ContentIdentity
content_identity(const ArtifactReference &reference);
[[nodiscard]] ContentIdentity
parse_content_identity(const detail::JsonValue &value);
[[nodiscard]] detail::JsonValue
content_identity_json(const ContentIdentity &identity);
[[nodiscard]] detail::JsonValue
artifact_reference_json(const ArtifactReference &reference);

} // namespace kamerton::contracts::protocol
