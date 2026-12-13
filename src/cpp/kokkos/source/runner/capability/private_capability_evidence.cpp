#include "private_capabilities.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <utility>

#include "../strict_scalar_evidence.hpp"
#include "../training/training_residency.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail::capability_detail {
namespace {
namespace wire = contracts::protocol::detail;
constexpr std::array<std::string_view, 2U> dtypes{"bf16", "fp32"};

const PrivateCapabilityRegistration &
scalar_registration(const Binding &binding) {
  const auto found = std::ranges::find(
      binding.registrations, "execution_environment_strict_scalar_semantics",
      &PrivateCapabilityRegistration::predicate_kind);
  if (found == binding.registrations.end()) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "execution registration is absent");
  }
  return *found;
}

JsonValue scalar_fields(const Binding &binding) {
  const auto &row = scalar_registration(binding);
  return compose_strict_scalar_evidence(
             *binding.assessment,
             {
                 .kind = row.predicate_kind,
                 .predicate_id = row.predicate_id,
                 .evaluation_classification = row.evaluation_classification,
                 .provider_route_id = row.provider_route_id,
                 .unsupported_reason_code = row.unsupported_reason_code,
             },
             device_key(binding))
      .fields;
}

std::size_t dtype_index(std::string_view dtype) {
  return static_cast<std::size_t>(std::ranges::find(dtypes, dtype) -
                                  dtypes.begin());
}

void append_string_fields(
    JsonObject &object,
    std::initializer_list<std::pair<std::string_view, std::string_view>>
        fields) {
  for (const auto &[name, value] : fields) {
    append(object, name, {.storage = std::string(value)});
  }
}
} // namespace

JsonValue device_key(const Binding &binding) {
  const auto &execution = binding.request->requested_execution();
  JsonObject target;
  append_string_fields(
      target, {
#ifdef KAMERTON_KOKKOS_BACKEND_OPENMP
                  {"scheme", "kokkos_openmp_cpu"},
#else
                  {"scheme", "hip_gcn_arch_name"},
#endif
                  {"value", binding.assessment->runtime.runtime_architecture},
              });
  JsonObject key;
  append_string_fields(key, {
                                {"engine_id", execution.target().engine_id},
                                {"backend_id", execution.target().backend_id},
                                {"provider_id", execution.target().provider_id},
                                {"device_id", execution.target().device_id},
                            });
  append(key, "target_identity", {.storage = std::move(target)});
  return {.storage = std::move(key)};
}

JsonValue dtype_rows(const Binding &binding) {
  JsonValue::Array rows;
  const auto &observations =
      binding.assessment->snapshot.data_type_capabilities();
  for (std::size_t index = 0U; index < dtypes.size(); ++index) {
    JsonObject row;
    append(row, "dtype", {.storage = std::string(dtypes[index])});
    append(
        row, "type_present",
        wire::dtype_capability_answer_json(observations[index].type_present()));
    append(row, "library_accelerated",
           wire::dtype_capability_answer_json(
               observations[index].library_accelerated()));
    append(row, "native_matrix_core_on_this_device",
           wire::dtype_capability_answer_json(
               observations[index].native_matrix_core_on_this_device()));
    rows.push_back({.storage = std::move(row)});
  }
  return {.storage = std::move(rows)};
}

contracts::CapabilityAnswer
predicate_value(const Binding &binding,
                const PrivateCapabilityRegistration &row) {
  if (row.dtype.empty()) {
    return contracts::capability_answer(
        row.predicate_kind == "target_identity_observed" ||
        binding.assessment->snapshot.strict_scalar_semantics_supported());
  }
  const auto &value = binding.assessment->snapshot.data_type_capabilities().at(
      dtype_index(row.dtype));
  if (row.predicate_kind == "route_available") {
    if (value.type_present() == contracts::CapabilityAnswer::not_claimed) {
      return contracts::CapabilityAnswer::not_claimed;
    }
    // This host witness is required for optimizer-state FP32 arithmetic, not
    // a repeatability experiment or an execution-mode admission switch.
    return contracts::capability_answer(
        value.type_present() == contracts::CapabilityAnswer::proven_true &&
        binding.assessment->snapshot.strict_scalar_semantics_supported());
  }
  if (row.predicate_kind == "type_present") {
    return value.type_present();
  }
  return row.predicate_kind == "library_accelerated"
             ? value.library_accelerated()
             : value.native_matrix_core_on_this_device();
}

JsonValue
evidence_reference(const Binding &binding,
                   const contracts::protocol::ArtifactReference &evidence,
                   ReferenceTarget target,
                   const PrivateCapabilityRegistration *registration) {
  const bool compiled =
      registration != nullptr &&
      registration->evaluation_classification == "compile_target";
  JsonValue::Array argv;
  for (const auto &argument : binding.producer_argv) {
    argv.push_back({.storage = argument});
  }
  JsonObject reference;
  append_string_fields(
      reference,
      {
          {"provenance_class", compiled ? "compile_target" : "runtime_query"},
          {"evidence_path", evidence.path()},
          {"evidence_media_type", evidence.media_type()},
          {"evidence_byte_count", evidence.byte_count()},
          {"evidence_sha256", evidence.sha256()},
          {"evidence_json_pointer", target.pointer},
      });
  append(reference, "producer_argv", {.storage = std::move(argv)});
  append(reference, "producer_exit_code",
         {.storage = wire::JsonNumber{.lexeme = "0", .value = 0.0}});
  append(reference, "producer_identity_sha256",
         {.storage = binding.producer_sha256});
  auto key = device_key(binding);
  if (compiled) {
    auto &object = std::get<JsonObject>(key.storage);
    append(reference, "target_identity", std::move(object.values.back()));
    JsonObject predicate;
    append(predicate, "predicate_id", {.storage = registration->predicate_id});
    append(predicate, "predicate_value",
           wire::dtype_capability_answer_json(
               predicate_value(binding, *registration)));
    append(reference, "capability_predicate",
           {.storage = std::move(predicate)});
  } else {
    append(reference, "query_id", {.storage = std::string(target.identity)});
    append(reference, "executed_device_identity", std::move(key));
  }
  return {.storage = std::move(reference)};
}

std::vector<std::byte> evidence_bytes(const Binding &binding) {
  auto value = scalar_fields(binding);
  auto &document = std::get<JsonObject>(value.storage);
  append(document, "registration_proposal_identity",
         contracts::protocol::content_identity_json(
             contracts::protocol::content_identity(
                 *binding.registration_proposal)));
  append(document, "producer_identity", producer_identity());
  JsonObject runtime;
  append(runtime, "device_name",
         {.storage = binding.assessment->runtime.device_name});
  append(
      runtime, "device_ordinal",
      {.storage = std::to_string(binding.assessment->runtime.device_ordinal)});
#ifdef KAMERTON_KOKKOS_BACKEND_OPENMP
  append(runtime, "openmp_concurrency",
         {.storage =
              std::to_string(binding.assessment->runtime.openmp_concurrency)});
  append(runtime, "target_architecture",
         {.storage = binding.assessment->runtime.runtime_architecture});
#else
  append(runtime, "gcn_arch_name",
         {.storage = binding.assessment->runtime.runtime_architecture});
#endif
  append(document, "runtime_device", {.storage = std::move(runtime)});
  append(document, "dtype_predicates", dtype_rows(binding));
  JsonValue::Array predicates;
  for (const auto &registration : binding.registrations) {
    JsonObject row;
    append(row, "predicate_id", {.storage = registration.predicate_id});
    append(row, "predicate_value",
           wire::dtype_capability_answer_json(
               predicate_value(binding, registration)));
    predicates.push_back({.storage = std::move(row)});
  }
  append(document, "predicate_observations",
         {.storage = std::move(predicates)});
  append(document, "topology_queries", topology_queries(binding));
  JsonObject compiled;
  append(compiled, "library_accelerated_kernels",
         {.storage = JsonValue::Array{}});
  append(compiled, "matrix_core_kernels", {.storage = JsonValue::Array{}});
  append(document, "compiled_route", {.storage = std::move(compiled)});
  if (binding.resident_forward_sequence != nullptr) {
    append(document, "resident_forward_sequence",
           wire::parse_protocol_json(wire::canonicalize_protocol_json(
               *binding.resident_forward_sequence)));
  }
  return wire::canonicalize_protocol_json(value);
}

JsonValue
capability_envelope(const Binding &binding,
                    const contracts::protocol::ArtifactReference &evidence,
                    std::string roster_sha256) {
  const auto execution = scalar_fields(binding);
  const auto &scalar_object =
      wire::require_object(execution, "execution evidence");
  const auto &assessment_id =
      wire::require_string(wire::required(scalar_object, "assessment_identity",
                                          "execution evidence"),
                           "assessment identity");
  JsonValue::Array predicates;
  for (std::size_t index = 0U; index < binding.registrations.size(); ++index) {
    const auto &registration = binding.registrations[index];
    auto key = device_key(binding);
    auto &row = std::get<JsonObject>(key.storage);
    append(row, "predicate_id", {.storage = registration.predicate_id});
    append(row, "predicate_value",
           wire::dtype_capability_answer_json(
               predicate_value(binding, registration)));
    const bool scalar = registration.predicate_kind ==
                        "execution_environment_strict_scalar_semantics";
    const auto pointer = scalar
                             ? std::string("/predicate_value")
                             : "/predicate_observations/" +
                                   std::to_string(index) + "/predicate_value";
    const auto query =
        scalar ? assessment_id
               : "cpp_kokkos.runtime_query." + registration.predicate_id;
    if (predicate_value(binding, registration) ==
        contracts::CapabilityAnswer::not_claimed) {
      append(row, "evidence_reference", {.storage = nullptr});
      std::string_view missing =
          "executed storage known answer for the selected Kokkos dtype route";
      if (registration.predicate_kind == "native_matrix_core_on_this_device") {
        missing = "same-device instruction/ISA proof for the selected Kokkos "
                  "dtype route";
      } else if (registration.predicate_kind == "library_accelerated") {
        missing = "executed accelerated-library proof for the selected Kokkos "
                  "dtype route";
      }
      append(row, "missing_proof", {.storage = std::string(missing)});
    } else {
      append(row, "evidence_reference",
             evidence_reference(binding, evidence,
                                {.pointer = pointer, .identity = query},
                                &registration));
    }
    predicates.push_back(std::move(key));
  }
  auto key = device_key(binding);
  auto &device = std::get<JsonObject>(key.storage);
  append(device, "topology", topology(binding, evidence));
  append(device, "dtype_capabilities", dtype_rows(binding));
  append(device, "instruction_routes", {.storage = JsonValue::Array{}});
  JsonValue::Array devices;
  devices.push_back(std::move(key));
  JsonObject result;
  append(result, "dtype_denominator_id",
         {
             .storage =
                 std::string(contracts::protocol::engine_protocol_contract_id),
         });
  append(result, "device_rows", {.storage = std::move(devices)});
  append(result, "predicate_rows", {.storage = std::move(predicates)});
  append(result, "selftest_fixture_roster_sha256",
         {.storage = std::move(roster_sha256)});
  append(result, "training_state_residency",
         proposed_training_state_residency());
  append(result, "repeatability",
         contracts::protocol::unassessed_repeatability_json(
             proposed_training_state_residency()));
  if (binding.resident_forward_sequence != nullptr) {
    append(result, "resident_forward_sequence",
           wire::parse_protocol_json(wire::canonicalize_protocol_json(
               *binding.resident_forward_sequence)));
  }
  return {.storage = std::move(result)};
}
} // namespace kamerton::kokkos::runner::detail::capability_detail
