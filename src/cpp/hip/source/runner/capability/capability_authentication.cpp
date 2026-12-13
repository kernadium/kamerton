#include "capability_authentication_internal.hpp"
#include "capability_route.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/runner/publication.hpp"

namespace kamerton::hip::runner::detail {
namespace {

constexpr std::string_view evidence_schema =
    "kamerton.cpp_hip_capability_evidence/v1";

[[noreturn]] void mismatch(std::string_view message) {
  throw RunnerError(RunnerErrorCode::output_set_mismatch, message);
}

} // namespace

inline namespace authentication_internal {

void require(bool condition, std::string_view message) {
  if (!condition) {
    mismatch(message);
  }
}

} // namespace authentication_internal

namespace {

/** Every reader defect, schema-level or joined, is one report mismatch. */
template <typename Check> void as_mismatch(Check &&check) {
  try {
    std::forward<Check>(check)();
  } catch (const RunnerError &error) {
    if (error.code() == RunnerErrorCode::output_set_mismatch) {
      throw;
    }
    mismatch(error.what());
  } catch (const std::exception &error) {
    mismatch(error.what());
  }
}

} // namespace

inline namespace authentication_internal {

[[nodiscard]] bool same_json(const JsonValue &left, const JsonValue &right) {
  return canonicalize_protocol_json(left) == canonicalize_protocol_json(right);
}

[[nodiscard]] const std::string &nonempty(const JsonValue &value,
                                          std::string_view role) {
  const auto &text = require_string(value, role);
  require(!text.empty(), "capability text must be nonempty");
  return text;
}

[[nodiscard]] bool same_json(const JsonValue &value,
                             std::span<const std::byte> canonical) {
  return std::ranges::equal(canonicalize_protocol_json(value), canonical);
}

} // namespace authentication_internal

namespace {

/** Validates the evidence artifact itself: exact RFC 8785 bytes, schema,
 * recomputed assessment identity and the producer it names. */
[[nodiscard]] EvidenceContext evidence_context(
    std::span<const ::kamerton::artifacts::ArtifactPayload> outputs) {
  require(outputs.size() == 1U &&
              outputs.front().reference().name() == "capability_evidence",
          "capabilities publishes exactly its evidence artifact");
  const auto &payload = outputs.front();
  auto document = parse_protocol_json(payload.bytes());
  require(
      std::ranges::equal(canonicalize_protocol_json(document), payload.bytes()),
      "capability evidence must be exact RFC 8785 bytes");
  const auto &evidence = require_object(document, "capability evidence");
  require(require_string(required(evidence, "schema", "evidence"), "schema") ==
              evidence_schema,
          "capability evidence schema is unsupported");
  // The identity covers the document without itself: erase it from a second
  // parse (moving values, never copying them) and hash the canonical rest.
  auto material = parse_protocol_json(payload.bytes());
  auto &fields = std::get<JsonObject>(material.storage);
  const auto identity = std::ranges::find(fields.names, "assessment_identity");
  require(identity != fields.names.end(),
          "capability evidence has no assessment identity");
  const auto position = std::ranges::distance(fields.names.begin(), identity);
  fields.names.erase(identity);
  fields.values.erase(fields.values.begin() + position);
  require(
      cryptography::sha256_hex(canonicalize_protocol_json(material)) ==
          require_string(required(evidence, "assessment_identity", "evidence"),
                         "assessment_identity"),
      "capability evidence assessment identity does not recompute");
  const auto producer = require_string(
      required(evidence, "producer_identity_sha256", "evidence"), "producer");
  require(is_lower_sha256(producer),
          "capability producer identity is not a SHA-256");
  return {
      .output = &payload.reference(),
      .document = std::move(document),
      .producer_identity_sha256 = producer,
      .device_key = {},
      .target_identity = {},
      .producer_argv = std::nullopt,
      .provider_route_id = "",
  };
}

void validate_capacity_value(const JsonValue &value) {
  const auto &capacity = require_object(value, "capacity");
  constexpr std::array<std::string_view, 3U> fields{
      "bytes_per_instance",
      "instance_count",
      "sharing_scope_id",
  };
  require_exact_fields(capacity, fields, "capacity");
  require(is_canonical_positive_u64(require_string(
              required(capacity, "bytes_per_instance", "capacity"), "bytes")) &&
              is_canonical_positive_u64(require_string(
                  required(capacity, "instance_count", "capacity"), "count")),
          "reported capacity is not canonical");
  static_cast<void>(
      nonempty(required(capacity, "sharing_scope_id", "capacity"), "scope"));
}

void validate_not_applicable(
    const JsonObject &slot,
    const std::map<std::string, contracts::CapabilityAnswer, std::less<>>
        &predicates) {
  constexpr std::array<std::string_view, 3U> fields{
      "slot_state",
      "reason_code",
      "route_predicate",
  };
  require_exact_fields(slot, fields, "fact slot");
  const auto &route = require_object(
      required(slot, "route_predicate", "fact slot"), "route_predicate");
  constexpr std::array<std::string_view, 2U> route_fields{
      "predicate_id",
      "predicate_value",
  };
  require_exact_fields(route, route_fields, "route_predicate");
  const auto &identity =
      require_string(required(route, "predicate_id", "route"), "predicate");
  const auto *registration = find_capability_registration(identity);
  const auto found = predicates.find(identity);
  require(registration != nullptr && found != predicates.end() &&
              found->second == contracts::CapabilityAnswer::proven_false &&
              !require_boolean(required(route, "predicate_value", "route"),
                               "predicate_value") &&
              require_string(required(slot, "reason_code", "fact slot"),
                             "reason") == registration->unsupported_reason_code,
          "not-applicable fact slot does not name its false route predicate");
}

void validate_fact_slot(const JsonValue &value, std::string_view fact_id,
                        const std::map<std::string, contracts::CapabilityAnswer,
                                       std::less<>> &predicates,
                        EvidenceContext &context) {
  const auto &slot = require_object(value, "fact slot");
  const auto &state =
      require_string(required(slot, "slot_state", "fact slot"), "slot_state");
  const auto query_id = runtime_query_id("topology." + std::string(fact_id));
  if (state == "reported") {
    constexpr std::array<std::string_view, 3U> fields{
        "slot_state",
        "value",
        "provenance",
    };
    require_exact_fields(slot, fields, "fact slot");
    const auto &reported = required(slot, "value", "fact slot");
    if (fact_id.ends_with(".capacity")) {
      validate_capacity_value(reported);
    } else {
      require(is_canonical_positive_u64(require_string(reported, "value")),
              "reported fact value is not a canonical positive integer");
    }
    validate_reference(required(slot, "provenance", "fact slot"),
                       {
                           .evaluation = CapabilityEvaluation::runtime_query,
                           .value = &reported,
                           .query_id = query_id,
                           .predicate_id = {},
                       },
                       context);
    return;
  }
  if (state == "not_exposed") {
    constexpr std::array<std::string_view, 3U> fields{
        "slot_state",
        "reason_code",
        "non_exposure_evidence",
    };
    require_exact_fields(slot, fields, "fact slot");
    static_cast<void>(
        nonempty(required(slot, "reason_code", "fact slot"), "reason_code"));
    const JsonValue result = text("not_exposed");
    validate_reference(required(slot, "non_exposure_evidence", "fact slot"),
                       {
                           .evaluation = CapabilityEvaluation::runtime_query,
                           .value = &result,
                           .query_id = query_id,
                           .predicate_id = {},
                       },
                       context);
    return;
  }
  require(state == "not_applicable", "fact slot state is unsupported");
  validate_not_applicable(slot, predicates);
}

void validate_topology(const JsonValue &value,
                       const std::map<std::string, contracts::CapabilityAnswer,
                                      std::less<>> &predicates,
                       EvidenceContext &context) {
  const auto &topology = require_object(value, "topology");
  constexpr std::array<std::string_view, 4U> fields{
      "compute_unit_count",
      "wave_width",
      "cache_hierarchy",
      "shared_memory_size",
  };
  require_exact_fields(topology, fields, "topology");
  for (const std::string_view fact :
       {"compute_unit_count", "wave_width", "shared_memory_size"}) {
    validate_fact_slot(required(topology, fact, "topology"), fact, predicates,
                       context);
  }
  const auto &hierarchy = require_object(
      required(topology, "cache_hierarchy", "topology"), "cache_hierarchy");
  constexpr std::array<std::string_view, 3U> levels{"l1", "l2", "llc"};
  require_exact_fields(hierarchy, levels, "cache_hierarchy");
  for (const auto level_name : levels) {
    const auto &level =
        require_object(required(hierarchy, level_name, "hierarchy"), "level");
    constexpr std::array<std::string_view, 2U> slots{"capacity", "line_size"};
    require_exact_fields(level, slots, "cache level");
    for (const auto slot : slots) {
      validate_fact_slot(required(level, slot, "cache level"),
                         "cache_hierarchy." + std::string(level_name) + "." +
                             std::string(slot),
                         predicates, context);
    }
  }
}

} // namespace

void validate_capability_refusal(const JsonValue &refusal) {
  as_mismatch([&] {
    const auto &record = require_object(refusal, "refusal");
    constexpr std::array<std::string_view, 4U> fields{
        "reason_code",
        "explanation",
        "capability_predicate_id",
        "predicate_value",
    };
    require_exact_fields(record, fields, "refusal");
    const auto &reason =
        nonempty(required(record, "reason_code", "refusal"), "reason_code");
    static_cast<void>(
        nonempty(required(record, "explanation", "refusal"), "explanation"));
    const auto *registration = find_capability_registration(nonempty(
        required(record, "capability_predicate_id", "refusal"), "predicate"));
    require(registration != nullptr &&
                registration->unsupported_reason_code == reason,
            "refusal does not name a registered predicate and its reason");
    require(!require_boolean(required(record, "predicate_value", "refusal"),
                             "predicate_value"),
            "a capability refusal carries the predicate that evaluated false");
  });
}

void validate_capabilities_result(
    const JsonValue &capabilities,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> outputs) {
  as_mismatch([&] {
    auto context = evidence_context(outputs);
    const auto &result = require_object(capabilities, "capabilities");
    // Complete capabilities envelope including the per-route initial
    // assessment.
    std::vector<std::string_view> fields{
        "dtype_denominator_id",     "device_rows",
        "predicate_rows",           "selftest_fixture_roster_sha256",
        "training_state_residency", "repeatability",
    };
    const bool resident =
        std::ranges::find(result.names, "resident_forward_sequence") !=
        result.names.end();
    if (resident) {
      fields.emplace_back("resident_forward_sequence");
      const auto &observed =
          required(result, "resident_forward_sequence", "capabilities");
      const auto &evidence = require_object(context.document, "evidence");
      require(
          same_json(observed, required(evidence, "resident_forward_sequence",
                                       "evidence")),
          "resident forward advertisement differs from its executed probe");
      const auto routes = declared_execution_routes();
      static_cast<void>(
          ::kamerton::contracts::protocol::parse_training_state_residency(
              observed, routes));
    }
    require_exact_fields(result, fields, "capabilities");
    require(
        same_json(required(result, "training_state_residency", "capabilities"),
                  declared_training_state_residency()),
        "training residency differs from the build-owned complete routes");
    require(same_json(
                required(result, "repeatability", "capabilities"),
                ::kamerton::contracts::protocol::unassessed_repeatability_json(
                    declared_training_state_residency())),
            "repeatability differs from the unassessed complete routes");
    require(require_string(required(result, "selftest_fixture_roster_sha256",
                                    "capabilities"),
                           "roster digest") == build_selftest_roster_sha256(),
            "capabilities binds another build-owned selftest roster");
    require(
        require_string(required(result, "dtype_denominator_id", "capabilities"),
                       "dtype_denominator_id") ==
            ::kamerton::contracts::protocol::engine_protocol_contract_id,
        "capabilities binds another dtype denominator");
    const auto &devices =
        require_array(required(result, "device_rows", "capabilities"), "rows");
    require(devices.size() == 1U,
            "the one executable device route contributes exactly one row");
    const auto &row = require_object(devices.front(), "device row");
    constexpr std::array<std::string_view, 8U> row_fields{
        "engine_id",          "backend_id",         "provider_id",
        "device_id",          "target_identity",    "topology",
        "dtype_capabilities", "instruction_routes",
    };
    require_exact_fields(row, row_fields, "device row");
    validate_device_key(row, request, context);
    const auto predicates = validate_predicate_rows(
        required(result, "predicate_rows", "capabilities"), context);
    validate_dtype_rows(required(row, "dtype_capabilities", "device row"),
                        predicates, context.provider_route_id);
    validate_topology(required(row, "topology", "device row"), predicates,
                      context);
    // cpp_hip registers no instruction mechanism, so nothing may be advertised.
    require(require_array(required(row, "instruction_routes", "device row"),
                          "instruction_routes")
                .empty(),
            "cpp_hip claims no instruction route");
  });
}

} // namespace kamerton::hip::runner::detail
