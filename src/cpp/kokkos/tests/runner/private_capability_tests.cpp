#include "doctest/doctest.h"

#include <set>

#include "../../../test/process_test_support.hpp"
#include "../../../test/protocol_json_test_support.hpp"
#include "../../source/engine/graph/graph_error_boundary.hpp"
#include "../../source/runner/capability/private_capabilities.hpp"
#include "../../source/runner/training/training_residency.hpp"
#include "capability_test_support.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "process_fixture_support.hpp"
#include "registration_proposal.hpp"
#include "selftest/private_selftest_test_support.hpp"

namespace capability_test {
namespace detail = kamerton::kokkos::runner::detail;
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace support = kamerton::kokkos::runner::test_support;
namespace artifacts = kamerton::artifacts;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace engine = kamerton::kokkos::engine;
namespace contracts = kamerton::contracts;

namespace {

artifacts::ArtifactPayload proposal(std::vector<std::byte> bytes = {}) {
  if (bytes.empty()) {
    bytes = artifacts::read_bounded_file(KAMERTON_KOKKOS_PROPOSAL_RESOURCE_PATH,
                                         65536U);
  }
  return {protocol::OutputDeclaration{
              "capability_registration_proposal",
              std::string(protocol::engine_protocol_contract_id),
              "application/json", "registration-proposal.json"},
          std::move(bytes)};
}

} // namespace

engine::detail::CapabilityAssessment observation() {
  namespace determinism = kamerton::determinism;
  const auto witnesses = determinism::observe_strict_scalar_semantics();
  const bool execution = std::ranges::all_of(
      witnesses, &determinism::StrictScalarWitnessResult::passed);
  // Synthetic projection-only runtime values; this host test executes no GPU.
  return {{.runtime_architecture =
               std::string(detail::registration_proposal::device_id),
           .device_name = "projection_only_device",
           .device_ordinal = 0,
           .hip_runtime_version = 0,
           .hip_driver_version = 0,
           .kokkos_version = 0,
           .compute_unit_count = 7U,
           .wave_width = 32U,
           .shared_memory_per_block = 4096U,
           .binary32_store_add = {0x3fc00000U, 0x3e800000U, 32U, 0x3fe00000U,
                                  0x3fe00000U},
           .bfloat16_store_add =
               {{{0x3f808000U, 0x3e800000U, 16U, 0x3fa0U, 0x3fa0U},
                 {0x3f818000U, 0x3e800000U, 16U, 0x3fa2U, 0x3fa2U}}},
           .openmp_concurrency = 4U},
          witnesses,
          {execution,
           execution ? determinism::strict_scalar_provider_identity
                     : std::string_view{},
           {contracts::DataTypeCapability(
                contracts::ElementDataType::bfloat16,
                {.type_present = contracts::CapabilityAnswer::proven_true}),
            contracts::DataTypeCapability(
                contracts::ElementDataType::binary32,
                {.type_present = contracts::CapabilityAnswer::proven_true})},
           true,
           false,
           false}};
}

protocol::RunnerRequest request(const wire::JsonValue &execution) {
  auto document = fixture::json(
      R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"private_capability_projection_only","verb":"capabilities","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[{"name":"capability_evidence","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","path":"outputs/capability.json"}]})");
  fixture::replace(
      document, "requested_execution",
      wire::parse_protocol_json(wire::canonicalize_protocol_json(execution)));
  return protocol::parse_request(wire::canonicalize_protocol_json(document));
}

namespace {

const wire::JsonValue &resolve(const wire::JsonValue &document,
                               std::string_view pointer) {
  const auto *value = &document;
  while (!pointer.empty()) {
    REQUIRE(pointer.front() == '/');
    const auto end = pointer.find('/', 1U);
    const auto name =
        pointer.substr(1U, end == std::string_view::npos ? end : end - 1U);
    if (const auto *object = std::get_if<wire::JsonObject>(&value->storage)) {
      value = &wire::required(*object, name, "evidence pointer");
    } else {
      value = &wire::require_array(*value, "pointer array")
                   .at(std::stoull(std::string(name)));
    }
    pointer = end == std::string_view::npos ? std::string_view{}
                                            : pointer.substr(end);
  }
  return *value;
}

} // namespace

std::string text(const wire::JsonObject &object, std::string_view field) {
  return wire::require_string(wire::required(object, field, "record"), field);
}

namespace {

std::size_t check_slots(const wire::JsonValue &value,
                        const wire::JsonValue &evidence) {
  const auto *object = std::get_if<wire::JsonObject>(&value.storage);
  if (object == nullptr) {
    return 0U;
  }
  if (std::ranges::find(object->names, "slot_state") != object->names.end()) {
    const bool reported = text(*object, "slot_state") == "reported";
    const auto &reference = wire::require_object(
        wire::required(
            *object, reported ? "provenance" : "non_exposure_evidence", "slot"),
        "reference");
    const auto pointer = text(reference, "evidence_json_pointer");
    const auto &resolved = resolve(evidence, pointer);
    if (reported) {
      CHECK(wire::canonicalize_protocol_json(resolved) ==
            wire::canonicalize_protocol_json(
                wire::required(*object, "value", "slot")));
    } else {
      CHECK(wire::require_string(resolved, "nonexposure") == "not_exposed");
    }
    return 1U;
  }
  std::size_t count = 0U;
  for (const auto &child : object->values) {
    count += check_slots(child, evidence);
  }
  return count;
}

void check_residency(const wire::JsonObject &capabilities) {
  const auto &actual =
      wire::required(capabilities, "training_state_residency", "capabilities");
  CHECK(wire::canonicalize_protocol_json(actual) ==
        wire::canonicalize_protocol_json(
            detail::proposed_training_state_residency()));
  const auto &rows = wire::require_array(actual, "residency");
  REQUIRE(rows.size() == 2U);
  std::set<std::string> dtypes;
  for (const auto &value : rows) {
    const auto &row = wire::require_object(value, "residency row");
    CHECK(text(row, "status") == "implemented");
    dtypes.insert(wire::parse_requested_execution(
                      wire::required(row, "resolved_execution", "row"))
                      .data_types()
                      .compute);
  }
  CHECK(dtypes == std::set<std::string>{"bf16", "fp32"});
}

void check_publication(
    const protocol::RunnerRequest &admitted,
    const kamerton::kokkos::runner::ExecutionResult &result) {
  const auto &payload = result.outputs().front();
  const auto directory =
      fixture::process::case_directory("private-capability-publication");
  const artifacts::PublicationPlan plan(
      admitted, {.request_directory = directory,
                 .report_destination = directory / "outputs/report.json"});
  artifacts::FilesystemArtifactWriter writer;
  static_cast<void>(artifacts::publish_artifacts(
      plan, result.outputs(), result.report_bytes(), writer));
  CHECK(std::ranges::equal(artifacts::read_bounded_file(
                               directory / payload.reference().path(), 65536U),
                           payload.bytes()));
  CHECK(std::ranges::equal(
      artifacts::read_bounded_file(directory / "outputs/report.json", 65536U),
      result.report_bytes()));
}

} // namespace

TEST_CASE("Should compose closed cpp_kokkos capabilities when authenticated "
          "prospective rows bind supplied observations") {
  // Given: independent declarations and explicitly synthetic runtime
  // observations.
  const auto inputs = support::private_selftest_inputs();
  const auto declarations = proposal();
  const auto admitted = request(inputs.execution);
  const std::array<std::string, 6U> argv{"kamerton-engine-cpp_kokkos",
                                         "capabilities",
                                         "--request",
                                         "request.json",
                                         "--report",
                                         "outputs/report.json"};
  // When: supplied host-only observations compose the same ordinary report.
  // A context-free caller cannot invent invocation evidence.
  CHECK(kamerton::kokkos::runner::execute_request(admitted, {}).exit_code() ==
        2U);
  const std::array caller_artifacts{declarations};
  CHECK(kamerton::kokkos::runner::execute_request(admitted, caller_artifacts,
                                                  argv)
            .exit_code() == 2U);
  const auto observed_device = observation();
  std::set<std::string> executed;
  const auto resident = detail::observe_resident_prediction(
      observed_device, [&](const auto &route) {
        executed.insert(
            wire::parse_requested_execution(route).data_types().compute);
      });
  const auto result = detail::compose_private_capabilities_report(
      admitted, declarations, inputs.inventory, inputs.roster,
      {.device = observed_device, .resident_forward_sequence = resident}, argv);
  REQUIRE(result.exit_code() == 0U);
  REQUIRE(result.outputs().size() == 1U);
  const auto report = wire::parse_protocol_json(result.report_bytes());
  const auto &root = wire::require_object(report, "report");
  const auto &capabilities =
      kamerton::test::required_object(root, "capabilities", "report");
  const auto &predicates = kamerton::test::required_array(
      capabilities, "predicate_rows", "capabilities");
  const auto &payload = result.outputs().front();
  const auto evidence = wire::parse_protocol_json(payload.bytes());
  // Then: the complete roster, all 10 predicates and real-byte references
  // close.
  const std::set<std::string> capability_keys(capabilities.names.begin(),
                                              capabilities.names.end());
  CHECK(capability_keys ==
        std::set<std::string>{"dtype_denominator_id", "device_rows",
                              "predicate_rows", "resident_forward_sequence",
                              "selftest_fixture_roster_sha256",
                              "training_state_residency", "repeatability"});
  CHECK(wire::canonicalize_protocol_json(
            wire::required(capabilities, "repeatability", "capabilities")) ==
        wire::canonicalize_protocol_json(
            protocol::unassessed_repeatability_json(wire::required(
                capabilities, "training_state_residency", "capabilities"))));
  CHECK(executed == std::set<std::string>{"bf16", "fp32"});
  CHECK(wire::canonicalize_protocol_json(wire::required(
            capabilities, "resident_forward_sequence", "capabilities")) ==
        wire::canonicalize_protocol_json(
            wire::required(wire::require_object(evidence, "evidence"),
                           "resident_forward_sequence", "evidence")));
  CHECK(text(capabilities, "selftest_fixture_roster_sha256") ==
        detail::private_authenticated_selftest_roster_sha256({
            .inventory = inputs.inventory,
            .roster = inputs.roster,
        }));
  REQUIRE(predicates.size() == 10U);
  for (const auto &value : predicates) {
    const auto &row = wire::require_object(value, "predicate");
    const auto answer = wire::require_dtype_capability_answer(
        wire::required(row, "predicate_value", "predicate"));
    if (answer == contracts::CapabilityAnswer::not_claimed) {
      CHECK(wire::is_null(
          wire::required(row, "evidence_reference", "predicate")));
      CHECK_FALSE(text(row, "missing_proof").empty());
      continue;
    }
    const auto &reference =
        kamerton::test::required_object(row, "evidence_reference", "predicate");
    CHECK(text(reference, "evidence_sha256") == payload.reference().sha256());
    CHECK(text(reference, "evidence_byte_count") ==
          payload.reference().byte_count());
    if (text(reference, "provenance_class") == "compile_target") {
      CHECK_FALSE(wire::require_boolean(
          wire::required(row, "predicate_value", "row"), "predicate"));
    }
    CHECK(wire::canonicalize_protocol_json(
              resolve(evidence, text(reference, "evidence_json_pointer"))) ==
          wire::canonicalize_protocol_json(
              wire::required(row, "predicate_value", "predicate")));
  }
  const auto &device =
      wire::require_object(kamerton::test::required_array(
                               capabilities, "device_rows", "capabilities")
                               .front(),
                           "device");
  CHECK(kamerton::test::required_array(device, "instruction_routes", "device")
            .empty());
  const auto &topology =
      kamerton::test::required_object(device, "topology", "device");
  CHECK(check_slots(wire::required(device, "topology", "device"), evidence) ==
        9U);
  const auto &compute_unit_slot = kamerton::test::required_object(
      topology, "compute_unit_count", "topology");
  if (detail::registration_proposal::backend_id == "kokkos_openmp") {
    CHECK(text(compute_unit_slot, "slot_state") == "not_exposed");
    CHECK(text(compute_unit_slot, "reason_code") ==
          "runtime_query_not_exposed");
    const auto &runtime_device = kamerton::test::required_object(
        wire::require_object(evidence, "evidence"), "runtime_device",
        "evidence");
    CHECK(text(runtime_device, "openmp_concurrency") == "4");
  } else {
    CHECK(text(compute_unit_slot, "value") == "7");
  }
  check_residency(capabilities);
  check_publication(admitted, result);
}

TEST_CASE("Should preserve target refusal when the supplied runtime identity "
          "is absent or different") {
  // Given: a complete authenticated declaration and two actual-identity
  // failures.
  const auto inputs = support::private_selftest_inputs();
  const auto declarations = proposal();
  const auto admitted = request(inputs.execution);
  const std::array<std::string, 6U> argv{"kamerton-engine-cpp_kokkos",
                                         "capabilities",
                                         "--request",
                                         "request.json",
                                         "--report",
                                         "outputs/report.json"};
  for (const std::string &architecture :
       {std::string{},
        std::string(detail::registration_proposal::device_id) + ":suffix"}) {
    auto observed = observation();
    observed.runtime.runtime_architecture = architecture;
    observed = engine::detail::assess_runtime_capability(observed.runtime);
    // When: the ordinary outcome refuses rather than normalizing/substituting.
    const auto result = detail::compose_private_capabilities_report(
        admitted, declarations, inputs.inventory, inputs.roster,
        {.device = observed, .resident_forward_sequence = std::nullopt}, argv);
    // Then: refusal is exit5, distinct from a crash, with no success artifact.
    const auto checked = kamerton::test::expect_failed_execution_report(
        result, 5, "target_identity_not_observed", "refusal");
    CHECK(text(checked.root, "status") == "capability_refused");
    CHECK(wire::is_null(wire::required(checked.root, "error", "report")));
    CHECK(
        wire::is_null(wire::required(checked.root, "capabilities", "report")));
  }
}

TEST_CASE("Should refuse incomplete capability registrations when closure or "
          "provenance changes") {
  // Given: exact retained descriptor bytes, separately authenticated after each
  // mutation.
  const auto complete = proposal();
  auto tampered =
      std::vector<std::byte>(complete.bytes().begin(), complete.bytes().end());
  tampered.front() ^= std::byte{1U};
  CHECK_THROWS_AS(
      artifacts::ArtifactPayload(complete.reference(), std::move(tampered)),
      artifacts::ArtifactError);
  const auto original = wire::parse_protocol_json(complete.bytes());
  for (const std::string mutation : {"missing", "duplicate", "foreign",
                                     "evaluation", "extra", "empty_dtype"}) {
    auto changed =
        wire::parse_protocol_json(wire::canonicalize_protocol_json(original));
    auto &rows = kamerton::test::mutable_array_field(
        changed, "capability_predicate_registration_proposals");
    if (mutation == "missing") {
      rows.pop_back();
    } else if (mutation == "duplicate") {
      rows.back() = wire::parse_protocol_json(
          wire::canonicalize_protocol_json(rows.front()));
    } else {
      auto &row = std::get<wire::JsonObject>(rows.front().storage);
      if (mutation == "foreign") {
        fixture::replace(
            rows.front(), "provider_route_id",
            {.storage = std::string("cpp_hip.rocm_hip.unknown_provider_a")});
      } else if (mutation == "evaluation") {
        fixture::replace(rows.front(), "evaluation_classification",
                         {.storage = std::string("compile_target")});
      } else if (mutation == "empty_dtype") {
        fixture::replace(rows.front(), "dtype", {.storage = std::string{}});
      } else {
        row.names.push_back("extra");
        row.values.push_back({.storage = false});
      }
    }
    // When: independent descriptor membership/closed fields are no longer
    // valid.
    const auto payload = proposal(wire::canonicalize_protocol_json(changed));
    // Then: shared parsing and engine-owned closure reject, never partial
    // success.
    CHECK_THROWS(
        static_cast<void>(detail::private_capability_registrations(payload)));
  }
}

TEST_CASE("Should report both availability votes when host witnesses or "
          "executed storage probes fail") {
  // Given: independent registered descriptors and synthetic device inputs.
  const auto registrations =
      detail::private_capability_registrations(proposal());
  auto observed = observation();
  const detail::capability_detail::Binding binding{
      .request = nullptr,
      .assessment = &observed,
      .registrations = registrations,
      .producer_argv = {},
      .producer_sha256 = {},
      .registration_proposal = nullptr};
  const auto vote = [&](std::string_view dtype) {
    const auto found =
        std::ranges::find_if(registrations, [&](const auto &row) {
          return row.dtype == dtype && row.predicate_kind == "route_available";
        });
    REQUIRE(found != registrations.end());
    return detail::capability_detail::predicate_value(binding, *found) ==
           contracts::CapabilityAnswer::proven_true;
  };
  REQUIRE(vote("fp32"));
  REQUIRE(vote("bf16"));
  // When: one actual-storage word differs; the ordinary assessment owns votes.
  observed.runtime.binary32_store_add.observed_stored_bits ^= 1U;
  observed = engine::detail::assess_runtime_capability(observed.runtime);
  // Then: only that dtype becomes unavailable, with no scalar GPU inference.
  CHECK_FALSE(vote("fp32"));
  CHECK(vote("bf16"));
  observed = observation();
  observed.scalar_witnesses.front().observed_bits ^= 1U;
  observed.snapshot = engine::CapabilitySnapshot{
      false, {},    observed.snapshot.data_type_capabilities(),
      true,  false, false};
  CHECK_FALSE(vote("fp32"));
  CHECK_FALSE(vote("bf16"));
  const auto scalar = std::ranges::find(
      registrations, "execution_environment_strict_scalar_semantics",
      &detail::PrivateCapabilityRegistration::predicate_kind);
  REQUIRE(scalar != registrations.end());
  CHECK(scalar->dtype.empty()); // wire null, not a GPU dtype claim
  CHECK(detail::capability_detail::predicate_value(binding, *scalar) ==
        contracts::CapabilityAnswer::proven_false);
}

TEST_CASE("Should reach the actual capability query when ordinary invocation "
          "resources authenticate but no execution context exists") {
  // Given: the actual build-owned approved rows/roster and a closed request;
  // this host-only unit deliberately creates no Kokkos context or GPU job.
  const auto inputs = support::private_selftest_inputs();
  const auto admitted = request(inputs.execution);
  const std::array<std::string, 6U> argv{"kamerton-engine-cpp_kokkos",
                                         "capabilities",
                                         "--request",
                                         "request.json",
                                         "--report",
                                         "outputs/report.json"};
  // When: ordinary dispatch authenticates its image-owned resources and
  // reaches the capability query.
  const auto result =
      kamerton::kokkos::runner::execute_request(admitted, {}, argv);
  // Then: the genuine missing-context runtime failure is neither a capability
  // refusal, fabricated success nor operation_not_implemented.
  const auto checked = kamerton::test::expect_failed_execution_report(
      result, 1, "unsupported_execution_profile");
  CHECK(wire::is_null(wire::required(checked.root, "capabilities", "report")));
  CHECK(wire::is_null(wire::required(checked.root, "refusal", "report")));
}

} // namespace capability_test
