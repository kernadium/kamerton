#include "private_capabilities.hpp"

#include <algorithm>
#include <array>
#include <set>

#include "../training/training_residency.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "registration_proposal.hpp"

namespace kamerton::kokkos::runner::detail {
namespace {
namespace wire = contracts::protocol::detail;
constexpr std::array<std::string_view, 6U> fields{
    "provider_route_id",
    "dtype",
    "predicate_kind",
    "predicate_id",
    "evaluation_classification",
    "unsupported_reason_code",
};
constexpr std::array<std::string_view, 2U> dtypes{"bf16", "fp32"};
constexpr std::array<std::string_view, 3U> kinds{
    "type_present",
    "library_accelerated",
    "native_matrix_core_on_this_device",
};

[[noreturn]] void invalid() {
  throw RunnerError(
      RunnerErrorCode::invalid_artifact,
      "cpp_kokkos capability registrations are not the complete closed roster");
}

std::string text(const wire::JsonObject &object, std::string_view field) {
  return wire::require_string(wire::required(object, field, "registration"),
                              field);
}

std::string dtype(const wire::JsonObject &object) {
  const auto &value = wire::required(object, "dtype", "registration");
  if (wire::is_null(value)) {
    return {};
  }
  auto name = wire::require_string(value, "dtype");
  if (name.empty()) {
    invalid();
  }
  return name;
}

std::string_view expected_evaluation(const PrivateCapabilityRegistration &row) {
  bool runtime = true;
  if (row.dtype.empty()) {
    if (row.predicate_kind != "target_identity_observed" &&
        row.predicate_kind != "execution_environment_strict_scalar_semantics") {
      invalid();
    }
  } else {
    if (row.predicate_kind == "route_available" &&
        (row.dtype == "fp32" || row.dtype == "bf16")) {
      return "runtime_query";
    }
    if (std::ranges::find(dtypes, row.dtype) == dtypes.end() ||
        std::ranges::find(kinds, row.predicate_kind) == kinds.end()) {
      invalid();
    }
    runtime = row.predicate_kind == "type_present";
  }
  return runtime ? "runtime_query" : "compile_target";
}

void require_registration(const PrivateCapabilityRegistration &row) {
  const std::string route =
      std::string(registration_proposal::engine_id) + "." +
      std::string(registration_proposal::backend_id) + "." +
      std::string(registration_proposal::provider_id);
  const auto expected_id =
      row.predicate_kind == "route_available"
          ? std::string(registration_proposal::engine_id) + "_" +
                std::string(registration_proposal::backend_id) + "_" +
                row.dtype + "_route_available"
          : route + "." + (row.dtype.empty() ? "" : row.dtype + ".") +
                row.predicate_kind;
  if (row.provider_route_id != route || row.predicate_id != expected_id ||
      row.unsupported_reason_code.empty()) {
    invalid();
  }
  if (row.evaluation_classification != expected_evaluation(row)) {
    invalid();
  }
}

void require_proposal_routes(const wire::JsonObject &object) {
  if (text(object, "schema") !=
          "kamerton.kokkos-inactive-registration-proposal/v1" ||
      wire::require_boolean(wire::required(object, "registered", "proposal"),
                            "registered")) {
    invalid();
  }
  std::vector<std::vector<std::byte>> declared;
  declared.push_back(wire::canonicalize_protocol_json(
      wire::required(object, "requested_execution", "proposal")));
  for (const auto &entry : wire::require_array(
           wire::required(object, "additional_requested_execution_proposals",
                          "proposal"),
           "additional routes")) {
    const auto &row = wire::require_object(entry, "route proposal");
    if (wire::require_boolean(
            wire::required(row, "registered", "route proposal"),
            "registered")) {
      invalid();
    }
    declared.push_back(wire::canonicalize_protocol_json(
        wire::required(row, "requested_execution", "route proposal")));
  }
  const auto residency = proposed_training_state_residency();
  std::vector<std::vector<std::byte>> compiled;
  for (const auto &entry : wire::require_array(residency, "compiled routes")) {
    compiled.push_back(wire::canonicalize_protocol_json(
        wire::required(wire::require_object(entry, "compiled route"),
                       "resolved_execution", "compiled route")));
  }
  std::ranges::sort(declared);
  std::ranges::sort(compiled);
  if (declared != compiled) {
    throw RunnerError(
        RunnerErrorCode::invalid_artifact,
        "Capability proposal routes differ from the compiled engine's complete "
        "route set. "
        "Source-copy metadata cannot substitute another engine, provider or "
        "configuration. "
        "Rebuild with the intended current proposal; do not restore outer "
        "fingerprints, omit routes or allow fallback. "
        "This runtime configuration-integrity invariant is non-waivable.");
  }
}
} // namespace

std::vector<PrivateCapabilityRegistration>
private_capability_registrations(const artifacts::ArtifactPayload &proposal) {
  if (proposal.reference().contract_id() !=
          contracts::protocol::engine_protocol_contract_id ||
      proposal.reference().media_type() != "application/json") {
    invalid();
  }
  const auto document = wire::parse_protocol_json(proposal.bytes());
  const auto &object = wire::require_object(document, "registration proposal");
  require_proposal_routes(object);
  const auto &rows = wire::require_array(
      wire::required(object, "capability_predicate_registration_proposals",
                     "proposal"),
      "registrations");
  if (rows.size() != 10U) {
    invalid();
  }
  std::vector<PrivateCapabilityRegistration> result;
  std::set<std::pair<std::string, std::string>> tuples;
  std::set<std::string> ids;
  for (const auto &value : rows) {
    const auto &row = wire::require_object(value, "registration");
    wire::require_exact_fields(row, fields, "registration");
    PrivateCapabilityRegistration registration{
        .provider_route_id = text(row, fields[0]),
        .dtype = dtype(row),
        .predicate_kind = text(row, fields[2]),
        .predicate_id = text(row, fields[3]),
        .evaluation_classification = text(row, fields[4]),
        .unsupported_reason_code = text(row, fields[5]),
    };
    require_registration(registration);
    if (!tuples.emplace(registration.dtype, registration.predicate_kind)
             .second ||
        !ids.insert(registration.predicate_id).second) {
      invalid();
    }
    result.push_back(std::move(registration));
  }
  std::ranges::sort(result, {}, &PrivateCapabilityRegistration::predicate_id);
  return result;
}
} // namespace kamerton::kokkos::runner::detail
