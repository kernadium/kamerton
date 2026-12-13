#pragma once

#include <optional>

#include "kamerton/configuration/detail/json.hpp"
#include "kamerton/contracts/capability_snapshot.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/request.hpp"

namespace kamerton::contracts::protocol {
namespace json_fields = ::kamerton::configuration::json_fields;
} // namespace kamerton::contracts::protocol

namespace kamerton::contracts::protocol::detail {
using ::kamerton::configuration::detail::clone_json_value;
using ::kamerton::configuration::detail::JsonNumber;
using ::kamerton::configuration::detail::JsonObject;
using ::kamerton::configuration::detail::JsonValue;

[[nodiscard]] JsonValue parse_protocol_json(std::span<const std::byte> bytes);
/** Strict-fixture bridge: only generator_receipt.python_startup.hash_kat
 * accepts a signed int64 token, retained as text. Protocol parsing and raw
 * fixture authentication stay strict. */
[[nodiscard]] JsonValue
parse_strict_math_fixture_json(std::span<const std::byte> bytes);
[[nodiscard]] std::vector<std::byte>
canonicalize_protocol_json(const JsonValue &value);

/** Closed ordinary report envelope only, not producer authentication or a
 * successful outcome. Absence means noncanonical bytes; parse/schema errors
 * propagate so each engine retains its existing error translation. */
[[nodiscard]] std::optional<JsonValue>
parse_canonical_engine_report(std::span<const std::byte> bytes,
                              std::string_view role);
[[nodiscard]] const JsonObject &
require_engine_report_provenance(const JsonObject &report,
                                 std::string_view report_role);

[[nodiscard]] const JsonObject &require_object(const JsonValue &value,
                                               std::string_view role);
[[nodiscard]] const JsonValue &required(const JsonObject &object,
                                        std::string_view field,
                                        std::string_view role);
void require_exact_fields(const JsonObject &object,
                          std::span<const std::string_view> expected,
                          std::string_view role);
[[nodiscard]] inline const JsonObject &
require_exact_object(const JsonValue &value,
                     std::span<const std::string_view> expected,
                     std::string_view role) {
  const JsonObject &object = require_object(value, role);
  require_exact_fields(object, expected, role);
  return object;
}
[[nodiscard]] const std::string &require_string(const JsonValue &value,
                                                std::string_view role);
[[nodiscard]] bool require_boolean(const JsonValue &value,
                                   std::string_view role);
/** Closed dtype-only wire answer; other predicate readers remain boolean. */
[[nodiscard]] CapabilityAnswer
require_dtype_capability_answer(const JsonValue &value);
[[nodiscard]] JsonValue dtype_capability_answer_json(CapabilityAnswer value);
[[nodiscard]] const JsonValue::Array &require_array(const JsonValue &value,
                                                    std::string_view role);
[[nodiscard]] bool is_null(const JsonValue &value) noexcept;

[[nodiscard]] RequestedExecution
parse_requested_execution(const JsonValue &value);
[[nodiscard]] ArtifactReference parse_artifact_reference(const JsonValue &value,
                                                         std::string_view role);
[[nodiscard]] OutputDeclaration
parse_output_declaration(const JsonValue &value);

[[nodiscard]] bool is_lower_sha256(std::string_view value) noexcept;
[[nodiscard]] bool
is_ascii_protocol_identifier(std::string_view value) noexcept;
[[nodiscard]] bool is_request_id(std::string_view value) noexcept;
[[nodiscard]] bool is_artifact_name(std::string_view value) noexcept;
[[nodiscard]] bool is_contract_id(std::string_view value) noexcept;
[[nodiscard]] bool is_media_type(std::string_view value) noexcept;
[[nodiscard]] bool is_declared_path(std::string_view value) noexcept;
[[nodiscard]] bool is_canonical_positive_u64(std::string_view value) noexcept;

} // namespace kamerton::contracts::protocol::detail
