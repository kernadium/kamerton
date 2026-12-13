#include "../../backend/hip_device/hip_execution_routes.hpp"
#include "capability_evidence_internal.hpp"
#include "capability_route.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::hip::runner::detail {
namespace {

constexpr std::string_view evidence_schema =
    "kamerton.cpp_hip_capability_evidence/v1";

[[nodiscard]] JsonValue boolean(bool value) { return {.storage = value}; }

} // namespace

inline namespace evidence_internal {

[[nodiscard]] JsonValue object(JsonObject value) {
  return {.storage = std::move(value)};
}

} // namespace evidence_internal

namespace {

[[nodiscard]] std::string word_text(std::uint32_t word) {
  constexpr std::string_view digits = "0123456789abcdef";
  std::string result = "0x00000000";
  for (std::size_t index = 0U; index < 8U; ++index) {
    result.at(9U - index) = digits.at((word >> (index * 4U)) & 0xfU);
  }
  return result;
}

[[nodiscard]] JsonValue words(std::span<const std::uint32_t> values) {
  JsonValue::Array array;
  for (const auto value : values) {
    array.push_back(text(word_text(value)));
  }
  return {.storage = std::move(array)};
}

[[nodiscard]] JsonValue target_identity(const EvidenceBinding &binding) {
  JsonObject identity;
  append(identity, "scheme", text(binding.target_scheme));
  append(identity, "value", text(binding.architecture));
  return object(std::move(identity));
}

[[nodiscard]] JsonObject device_key_fields(const EvidenceBinding &binding) {
  const auto &execution = *binding.execution;
  JsonObject key;
  append(key, "engine_id", text(execution.target().engine_id));
  append(key, "backend_id", text(execution.target().backend_id));
  append(key, "provider_id", text(execution.target().provider_id));
  append(key, "device_id", text(execution.target().device_id));
  append(key, "target_identity", target_identity(binding));
  return key;
}

[[nodiscard]] JsonObject common_reference(const EvidenceBinding &binding,
                                          std::string_view provenance_class,
                                          const ReferenceTarget &target) {
  JsonValue::Array argv;
  for (const auto &argument : binding.publication->producer_argv) {
    argv.push_back(text(argument));
  }
  JsonObject reference;
  append(reference, "provenance_class", text(provenance_class));
  append(reference, "evidence_path", text(binding.declaration->path()));
  append(reference, "evidence_media_type",
         text(binding.declaration->media_type()));
  append(reference, "evidence_byte_count", text(binding.byte_count));
  append(reference, "evidence_sha256", text(binding.sha256));
  append(reference, "evidence_json_pointer", text(target.pointer));
  append(reference, "producer_argv", {.storage = std::move(argv)});
  append(reference, "producer_exit_code",
         {.storage = JsonNumber{.lexeme = "0", .value = 0.0}});
  append(reference, "producer_identity_sha256",
         text(binding.publication->producer_identity_sha256));
  return reference;
}

} // namespace

inline namespace evidence_internal {

/** runtime_query delta: `target.identity` is the query identity. */
[[nodiscard]] JsonValue runtime_query_reference(const EvidenceBinding &binding,
                                                const ReferenceTarget &target) {
  auto reference = common_reference(binding, "runtime_query", target);
  append(reference, "query_id", text(target.identity));
  append(reference, "executed_device_identity",
         object(device_key_fields(binding)));
  return object(std::move(reference));
}

} // namespace evidence_internal

namespace {

[[nodiscard]] std::string_view admission_text(RouteAdmission admission) {
  switch (admission) {
  case RouteAdmission::admitted:
    return "admitted";
  case RouteAdmission::execution_catalog_refused:
    return "execution_catalog_refused";
  case RouteAdmission::device_route_refused:
    return "device_route_refused";
  }
  return "device_route_refused";
}

[[nodiscard]] JsonValue known_answer(const RouteKnownAnswer &answer) {
  if (!answer.executed) {
    return {.storage = nullptr};
  }
  JsonObject record;
  using TextField = std::pair<std::string_view, std::string_view>;
  const std::array<TextField, 5U> text_fields{
      TextField{"fixture_id", "hipblaslt_bf16_exact_matrix_product_v1"},
      TextField{"numeric_route", answer.numeric_route},
      TextField{"reduction_route", answer.reduction_route},
      TextField{"contraction_policy", answer.contraction_policy},
      TextField{"runtime_architecture", answer.runtime_architecture},
  };
  for (const auto &[key, value] : text_fields) {
    append(record, key, text(value));
  }
  using WordField = std::pair<std::string_view, std::span<const std::uint32_t>>;
  const std::array<WordField, 4U> word_fields{
      WordField{"left_words", bf16_known_answer_left_words},
      WordField{"right_words", bf16_known_answer_right_words},
      WordField{"expected_words", bf16_known_answer_expected_words},
      WordField{"observed_words", answer.observed_words},
  };
  for (const auto &[key, value] : word_fields) {
    append(record, key, words(value));
  }
  append(record, "device_ordinal", text(std::to_string(answer.device_ordinal)));
  return object(std::move(record));
}

[[nodiscard]] JsonValue
dtype_route_probes(const DeviceRouteObservation &observation) {
  JsonValue::Array probes;
  for (std::size_t index = 0U; index < dtype_denominator.size(); ++index) {
    JsonObject probe;
    append(probe, "dtype", text(dtype_denominator.at(index)));
    append(probe, "route_admission",
           text(admission_text(observation.admission.at(index))));
    JsonValue answer{.storage = nullptr};
    if (index == 0U) {
      answer = known_answer(observation.bf16_known_answer);
    }
    append(probe, "known_answer", std::move(answer));
    probes.push_back(object(std::move(probe)));
  }
  return {.storage = std::move(probes)};
}

[[nodiscard]] JsonValue
dtype_predicate_rows(std::span<const DtypePredicates> predicates) {
  JsonValue::Array rows;
  for (std::size_t index = 0U; index < predicates.size(); ++index) {
    JsonObject row;
    append(row, "dtype", text(dtype_denominator.at(index)));
    append(row, "type_present",
           dtype_capability_answer_json(predicates[index].type_present));
    append(row, "library_accelerated",
           dtype_capability_answer_json(predicates[index].library_accelerated));
    append(row, "native_matrix_core_on_this_device",
           dtype_capability_answer_json(
               predicates[index].native_matrix_core_on_this_device));
    rows.push_back(object(std::move(row)));
  }
  return {.storage = std::move(rows)};
}

[[nodiscard]] JsonValue runtime_device(const RuntimeDeviceObservation &device) {
  JsonObject record;
  append(record, "device_ordinal", text(std::to_string(device.device_ordinal)));
  append(record, "device_name", text(device.device_name));
  append(record, "gcn_arch_name", text(device.architecture));
  return object(std::move(record));
}

[[nodiscard]] JsonValue provider_predicates(const EvidenceBinding &binding) {
  JsonObject row;
  append(row, "predicate_id",
         text(capability_registration(binding.provider_route_id, "",
                                      target_identity_observed_kind)
                  .predicate_id));
  append(row, "predicate_value", boolean(true));
  JsonValue::Array rows;
  rows.push_back(object(std::move(row)));
  return {.storage = std::move(rows)};
}

/** Compile-artifact basis: unimplemented dtypes are route-specific, not a
 * substitute for the independently executed type/library predicates.
 * Retain offload targets and the project-owned kernel inventory as context,
 * not as proof of an ISA-wide negative. Matrix answers remain not_claimed
 * without same-device instruction proof. Dtype execution is separate. */
[[nodiscard]] JsonValue
compiled_route(const DeviceRouteObservation &observation) {
  JsonObject record;
  append(record, "offload_architectures",
         text(observation.compiled_offload_architectures));
  append(record, "matrix_core_kernels", {.storage = JsonValue::Array{}});
  JsonValue::Array unimplemented;
  unimplemented.push_back(text("fp32"));
  append(record, "unimplemented_dtype_routes",
         {.storage = std::move(unimplemented)});
  return object(std::move(record));
}

[[nodiscard]] const RuntimeDeviceObservation &
observed_device(const DeviceRouteObservation &observation) {
  if (!observation.device.has_value()) {
    throw std::logic_error(
        "device capabilities require an observed target identity");
  }
  return *observation.device;
}

/** The canonical evidence document and its assessment identity, which is the
 * SHA-256 of the canonical document before the identity is added. */
[[nodiscard]] std::vector<std::byte>
evidence_bytes(const EvidenceBinding &binding,
               const DeviceRouteObservation &observation) {
  const auto &device = observed_device(observation);
  JsonObject document;
  append(document, "schema", text(evidence_schema));
  append(document, "device_key", object(device_key_fields(binding)));
  append(document, "runtime_device", runtime_device(device));
  append(document, "provider_predicates", provider_predicates(binding));
  append(document, "dtype_predicates",
         dtype_predicate_rows(dtype_predicates(observation)));
  append(document, "dtype_route_probes", dtype_route_probes(observation));
  append(document, "compiled_route", compiled_route(observation));
  append(document, "topology_queries", topology_queries(device));
  append(document, "producer_identity_sha256",
         text(binding.publication->producer_identity_sha256));
  if (observation.resident_forward_sequence.has_value()) {
    append(document, "resident_forward_sequence",
           parse_protocol_json(*observation.resident_forward_sequence));
  }
  JsonValue value{.storage = std::move(document)};
  const auto assessment =
      cryptography::sha256_hex(canonicalize_protocol_json(value));
  append(std::get<JsonObject>(value.storage), "assessment_identity",
         text(assessment));
  return canonicalize_protocol_json(value);
}

} // namespace

inline namespace evidence_internal {

[[nodiscard]] std::string runtime_query_id(std::string_view subject) {
  return "cpp_hip.runtime_query." + std::string(subject);
}

} // namespace evidence_internal

namespace {

[[nodiscard]] std::size_t dtype_index(std::string_view dtype) {
  std::size_t index = 0U;
  while (dtype_denominator.at(index) != dtype) {
    ++index;
  }
  return index;
}

[[nodiscard]] contracts::CapabilityAnswer
predicate_value(const CapabilityRegistration &registration,
                std::span<const DtypePredicates> predicates) {
  if (registration.dtype.empty()) {
    return contracts::CapabilityAnswer::
        proven_true; // target identity observed: composition's precondition
  }
  const auto &row = predicates[dtype_index(registration.dtype)];
  if (registration.predicate_kind == type_present_kind) {
    return row.type_present;
  }
  if (registration.predicate_kind == library_accelerated_kind) {
    return row.library_accelerated;
  }
  return row.native_matrix_core_on_this_device;
}

[[nodiscard]] std::string
predicate_pointer(const CapabilityRegistration &registration) {
  if (registration.dtype.empty()) {
    return "/provider_predicates/0/predicate_value";
  }
  return "/dtype_predicates/" +
         std::to_string(dtype_index(registration.dtype)) + "/" +
         std::string(registration.predicate_kind);
}

[[nodiscard]] JsonValue
predicate_rows(const EvidenceBinding &binding,
               std::span<const DtypePredicates> predicates) {
  JsonValue::Array rows;
  for (const auto &registration : capability_registrations()) {
    if (registration.provider_route_id != binding.provider_route_id) {
      continue;
    }
    const auto value = predicate_value(registration, predicates);
    const auto pointer = predicate_pointer(registration);
    const auto query_id = runtime_query_id(registration.predicate_id);
    JsonObject row = device_key_fields(binding);
    append(row, "predicate_id", text(registration.predicate_id));
    append(row, "predicate_value", dtype_capability_answer_json(value));
    if (value == contracts::CapabilityAnswer::not_claimed) {
      append(row, "evidence_reference", {.storage = nullptr});
      std::string_view missing =
          "executed storage known answer for the selected dtype route";
      if (registration.predicate_kind == native_matrix_core_kind) {
        missing =
            "same-device instruction/ISA proof for the selected dtype route";
      } else if (registration.predicate_kind == library_accelerated_kind) {
        missing =
            "executed accelerated-library proof for the selected dtype route";
      }
      append(row, "missing_proof", text(missing));
    } else {
      // Current compile-target classifications have no resolving non-use
      // proof. They must stay not_claimed, never mint a Boolean reference.
      if (registration.evaluation == CapabilityEvaluation::compile_target) {
        throw std::logic_error(
            "compile-target dtype answer lacks a resolving proof");
      }
      append(row, "evidence_reference",
             runtime_query_reference(
                 binding, {.pointer = pointer, .identity = query_id}));
    }
    rows.push_back(object(std::move(row)));
  }
  return {.storage = std::move(rows)};
}

} // namespace

CapabilityProduct compose_device_capabilities(
    const configuration::ExecutionConfiguration &execution,
    const ::kamerton::contracts::protocol::OutputDeclaration &declaration,
    const DeviceRouteObservation &observation,
    const CapabilityPublication &publication) {
  if (!target_identity_observed(observation, execution.target().device_id)) {
    throw std::logic_error(
        "device capabilities require an observed target identity");
  }
  const auto &device = observed_device(observation);
  EvidenceBinding binding{
      .declaration = &declaration,
      .byte_count = {},
      .sha256 = {},
      .publication = &publication,
      .execution = &execution,
      .architecture = device.architecture,
      .target_scheme = device.target_scheme,
      .provider_route_id = bf16_provider_route_id,
  };
  auto bytes = evidence_bytes(binding, observation);
  binding.byte_count = std::to_string(bytes.size());
  binding.sha256 = cryptography::sha256_hex(bytes);
  const auto predicates = dtype_predicates(observation);
  JsonObject row = device_key_fields(binding);
  append(row, "topology", topology(binding, device));
  append(row, "dtype_capabilities", dtype_predicate_rows(predicates));
  append(row, "instruction_routes", {.storage = JsonValue::Array{}});
  JsonValue::Array device_rows;
  device_rows.push_back(object(std::move(row)));
  JsonObject capabilities;
  append(capabilities, "dtype_denominator_id",
         text(::kamerton::contracts::protocol::engine_protocol_contract_id));
  append(capabilities, "device_rows", {.storage = std::move(device_rows)});
  append(capabilities, "predicate_rows", predicate_rows(binding, predicates));
  append(capabilities, "selftest_fixture_roster_sha256",
         text(build_selftest_roster_sha256()));
  append(capabilities, "training_state_residency",
         declared_training_state_residency());
  append(capabilities, "repeatability",
         ::kamerton::contracts::protocol::unassessed_repeatability_json(
             declared_training_state_residency()));
  if (observation.resident_forward_sequence.has_value()) {
    append(capabilities, "resident_forward_sequence",
           parse_protocol_json(*observation.resident_forward_sequence));
  }
  return {
      .evidence_bytes = std::move(bytes),
      .capabilities = object(std::move(capabilities)),
  };
}

} // namespace kamerton::hip::runner::detail
