#include "kamerton/contracts/protocol/content_identity.hpp"

#include <array>
#include <utility>

namespace kamerton::contracts::protocol {
namespace {
namespace wire = detail;

void validate(const ContentIdentity &identity) {
  if (!wire::is_artifact_name(identity.name) ||
      !wire::is_contract_id(identity.contract_id) ||
      !wire::is_media_type(identity.media_type) ||
      !wire::is_canonical_positive_u64(identity.byte_count) ||
      !wire::is_lower_sha256(identity.sha256)) {
    throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                        "content identity is not canonical");
  }
}

} // namespace

ContentIdentity content_identity(const ArtifactReference &reference) {
  ContentIdentity result{
      .name = reference.name(),
      .contract_id = reference.contract_id(),
      .media_type = reference.media_type(),
      .byte_count = reference.byte_count(),
      .sha256 = reference.sha256(),
  };
  validate(result);
  return result;
}

ContentIdentity parse_content_identity(const wire::JsonValue &value) {
  constexpr std::array fields{
      std::string_view{"name"},       std::string_view{"contract_id"},
      std::string_view{"media_type"}, std::string_view{"byte_count"},
      std::string_view{"sha256"},
  };
  const auto &object = wire::require_object(value, "content identity");
  wire::require_exact_fields(object, fields, "content identity");
  const auto text = [&](std::string_view name) {
    return wire::require_string(
        wire::required(object, name, "content identity"), name);
  };
  ContentIdentity result{
      .name = text("name"),
      .contract_id = text("contract_id"),
      .media_type = text("media_type"),
      .byte_count = text("byte_count"),
      .sha256 = text("sha256"),
  };
  validate(result);
  return result;
}

wire::JsonValue content_identity_json(const ContentIdentity &identity) {
  validate(identity);
  wire::JsonObject object;
  object.names = {"name", "contract_id", "media_type", "byte_count", "sha256"};
  // An initializer_list<JsonValue> copies the recursive tree alternatives.
  // Move each freshly constructed scalar into the existing JSON owner instead.
  for (const auto *value : {
           &identity.name,
           &identity.contract_id,
           &identity.media_type,
           &identity.byte_count,
           &identity.sha256,
       }) {
    object.values.push_back({.storage = *value});
  }
  return {.storage = std::move(object)};
}

wire::JsonValue artifact_reference_json(const ArtifactReference &reference) {
  auto result = content_identity_json(content_identity(reference));
  auto &object = std::get<wire::JsonObject>(result.storage);
  object.names.emplace_back("path");
  object.values.push_back({.storage = reference.path()});
  if (!wire::is_declared_path(reference.path())) {
    throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                        "artifact reference path is not canonical");
  }
  return result;
}

} // namespace kamerton::contracts::protocol
