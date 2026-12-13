#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "capability_route.hpp"
#include "kamerton/hip/runner/publication.hpp"

// Helpers shared by capability_authentication.cpp and
// capability_authentication_rows.cpp. The inline namespace gives them external
// linkage under names distinct from the same-named helpers of other runner
// sources, while unqualified lookup inside detail still finds them.

namespace kamerton::hip::runner::detail::inline authentication_internal {

/** One reference's expected join: its provenance class, the exact value its
 * pointer must reach, and its class-specific delta. */
struct ReferenceExpectation final {
  CapabilityEvaluation evaluation;
  const JsonValue *value;
  std::string query_id;
  std::string predicate_id;
};

/** The published evidence and the joins every reference repeats, held as
 * canonical bytes: JsonValue copies are recursive and never taken here. */
struct EvidenceContext final {
  const ::kamerton::contracts::protocol::ArtifactReference *output;
  JsonValue document;
  std::string producer_identity_sha256;
  std::vector<std::byte> device_key;
  std::vector<std::byte> target_identity;
  std::optional<std::vector<std::byte>> producer_argv;
  std::string_view provider_route_id;
};

void require(bool condition, std::string_view message);
[[nodiscard]] bool same_json(const JsonValue &left, const JsonValue &right);
[[nodiscard]] const std::string &nonempty(const JsonValue &value,
                                          std::string_view role);
using ::kamerton::configuration::json_fields::text;
[[nodiscard]] bool same_json(const JsonValue &value,
                             std::span<const std::byte> canonical);
void validate_reference(const JsonValue &value,
                        const ReferenceExpectation &expected,
                        EvidenceContext &context);
[[nodiscard]] std::string runtime_query_id(std::string_view subject);
void validate_device_key(
    const JsonObject &row,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    EvidenceContext &context);
void validate_dtype_rows(
    const JsonValue &value,
    const std::map<std::string, contracts::CapabilityAnswer, std::less<>> &rows,
    std::string_view provider_route_id);
[[nodiscard]] std::map<std::string, contracts::CapabilityAnswer, std::less<>>
validate_predicate_rows(const JsonValue &value, EvidenceContext &context);

} // namespace kamerton::hip::runner::detail::inline authentication_internal
