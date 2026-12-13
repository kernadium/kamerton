#include "doctest/doctest.h"

// Host-safe capability tests: every device observation here is injected, so
// no case opens a HIP device and file order carries no GPU constraint.

#include "capability_report_test_support.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"

using namespace kamerton::hip::runner::capability_report_test_support;

namespace {

TEST_CASE(
    "Should govern route refusal by bound observations and never by "
    "the architecture name when given injected observations; the gcnArchName "
    "stays gfx1151 wherever the executed known answer is what fails") {
  // Given: injected observations; the gcnArchName stays gfx1151 wherever the
  // executed known answer is what fails.
  const auto request = capability::device_capabilities_request();
  const auto execution = capability::execution_of(request);
  const std::array<ObservationRow, 10U> rows{
      ObservationRow{.case_id = "present",
                     .change = [](auto &) {},
                     .refused_predicate = {}},
      ObservationRow{.case_id = "feature_suffix",
                     .change =
                         [](auto &observed) {
                           observed.device->architecture = "gfx1151:xnack-";
                           observed.bf16_known_answer.runtime_architecture =
                               "gfx1151:xnack-";
                         },
                     .refused_predicate = {}},
      ObservationRow{.case_id = "no_device",
                     .change = [](auto &observed) { observed.device.reset(); },
                     .refused_predicate = device_target_predicate},
      ObservationRow{
          .case_id = "foreign_architecture",
          .change =
              [](auto &observed) { observed.device->architecture = "gfx1100"; },
          .refused_predicate = device_target_predicate},
      ObservationRow{.case_id = "prefix_without_suffix_separator",
                     .change =
                         [](auto &observed) {
                           observed.device->architecture = "gfx11510";
                         },
                     .refused_predicate = device_target_predicate},
      ObservationRow{
          .case_id = "empty_architecture",
          .change =
              [](auto &observed) { observed.device->architecture.clear(); },
          .refused_predicate = device_target_predicate},
      ObservationRow{.case_id = "known_answer_mismatched_words",
                     .change =
                         [](auto &observed) {
                           observed.bf16_known_answer.observed_words = {
                               0x3f800000U, 0x3f800000U};
                         },
                     .refused_predicate = bf16_present_predicate},
      ObservationRow{
          .case_id = "known_answer_not_executed",
          .change = [](auto &observed) { observed.bf16_known_answer = {}; },
          .refused_predicate = {}},
      ObservationRow{.case_id = "known_answer_on_another_device",
                     .change =
                         [](auto &observed) {
                           observed.bf16_known_answer.device_ordinal = 1U;
                         },
                     .refused_predicate = {}},
      ObservationRow{.case_id = "bf16_not_admitted",
                     .change =
                         [](auto &observed) {
                           observed.admission.front() =
                               detail::RouteAdmission::device_route_refused;
                         },
                     .refused_predicate = {}}};
  // When: detail::parse_protocol_json exercises the stated case inputs.
  // Then: a false target refuses with its registered reason, whereas missing
  // dtype proof remains unclaimed and cannot create a capability refusal.
  for (const auto &row : rows) {
    check_refusal(row, execution);
  }
}

TEST_CASE("Should publish reverifiable five-field capabilities when an "
          "observed device route is composed") {
  // Given: an injected fully observed gfx1151 route.
  const auto request = capability::device_capabilities_request();
  // When: the capabilities report and its evidence are composed.
  const auto result = injected_capabilities(capability::observation());
  const auto report = detail::parse_protocol_json(result.report_bytes());
  // Then: publication reverifies every reference against the evidence; bf16 is
  // present and library-accelerated, matrix-core and fp32 stay unclaimed, and
  // the device row carries the observed target identity.
  require_published(request, result);
  REQUIRE(result.outputs().size() == 1U);
  const auto evidence =
      detail::parse_protocol_json(result.outputs().front().bytes());
  CHECK(capability::recorded_publication(report, evidence).producer_argv ==
        capability::canonical_argv());
  check_only_bf16_and_target(report);
  CHECK(std::get<std::string>(member(member(report, "capabilities"),
                                     "selftest_fixture_roster_sha256")
                                  .storage) ==
        detail::build_selftest_roster_sha256());
  const auto &device = capability::element(
      member(member(report, "capabilities"), "device_rows"), 0U);
  CHECK(std::get<std::string>(
            member(member(device, "target_identity"), "value").storage) ==
        "gfx1151");
  CHECK(std::get<JsonValue::Array>(member(device, "instruction_routes").storage)
            .empty());
  const auto residency =
      ::kamerton::contracts::protocol::parse_training_state_residency(
          member(member(report, "capabilities"), "training_state_residency"),
          detail::declared_execution_routes());
  REQUIRE(residency.size() == 1U);
  const auto &row = residency.front();
  CHECK(detail::parse_requested_execution(row.resolved_execution)
            .target()
            .backend_id == "rocm_hip");
#ifdef KAMERTON_HAS_HIP_DEVICE
  const auto expected = ::kamerton::contracts::protocol::
      TrainingStateResidencyStatus::implemented;
#else
  const auto expected = ::kamerton::contracts::protocol::
      TrainingStateResidencyStatus::not_started;
#endif
  CHECK(row.status == expected);
}

TEST_CASE("Should prove bf16 false when its bound executed known answer "
          "does not reproduce") {
  // Given: an observed gfx1151 device whose known answer returned mismatched
  // words.
  auto observed = capability::observation();
  observed.bf16_known_answer.observed_words = {0x3f800000U, 0x3f800000U};
  const auto request = capability::device_capabilities_request();
  // When: its capabilities are composed.
  const auto result = injected_capabilities(observed);
  const auto report = detail::parse_protocol_json(result.report_bytes());
  // Then: the same evidenced false answer is advertised and publication still
  // reverifies (the dtype row and predicate row agree).
  CHECK(capability::predicate_value(report, bf16_present_predicate) ==
        kamerton::contracts::CapabilityAnswer::proven_false);
  const auto refusal =
      detail::device_route_refusal(observed, capability::execution_of(request));
  REQUIRE(refusal.has_value());
  CHECK(refusal->capability_predicate_id == bf16_present_predicate);
  const auto result_refused = runner::refusal_result(request, *refusal);
  CHECK(result_refused.exit_code() == 5U);
  require_published(request, result);
  const auto refused_report =
      detail::parse_protocol_json(result_refused.report_bytes());
  CHECK(std::get<std::string>(
            member(member(refused_report, "refusal"), "capability_predicate_id")
                .storage) == bf16_present_predicate);
  CHECK_FALSE(std::get<bool>(
      member(member(refused_report, "refusal"), "predicate_value").storage));
  CHECK(std::holds_alternative<std::nullptr_t>(
      member(refused_report, "capabilities").storage));
}

TEST_CASE("Should reject a capabilities report when any advertised value, "
          "join or evidence reference is altered") {
  // Given: one valid composed report and single-point defects of it.
  const auto request = capability::device_capabilities_request();
  const auto valid = injected_capabilities(capability::observation());
  const auto rows = [](JsonValue &report) -> JsonValue & {
    return member(member(report, "capabilities"), "predicate_rows");
  };
  const auto device = [](JsonValue &report) -> JsonValue & {
    return element(member(member(report, "capabilities"), "device_rows"), 0U);
  };
  const std::array<ReportEdit, 15U> edits{
      ReportEdit{.case_id = "residency_missing_route",
                 .edit =
                     [](JsonValue &report) {
                       std::get<JsonValue::Array>(
                           member(member(report, "capabilities"),
                                  "training_state_residency")
                               .storage)
                           .pop_back();
                     }},
      ReportEdit{
          .case_id = "residency_foreign_route",
          .edit =
              [](JsonValue &report) {
                auto &row = element(member(member(report, "capabilities"),
                                           "training_state_residency"),
                                    0U);
                member(member(row, "resolved_execution"), "device_id").storage =
                    std::string("foreign_device");
              }},
      ReportEdit{.case_id = "residency_hardware_state_substitute",
                 .edit =
                     [](JsonValue &report) {
                       auto &row =
                           element(member(member(report, "capabilities"),
                                          "training_state_residency"),
                                   0U);
                       member(row, "status").storage =
                           std::string("not_applicable");
                     }},
      ReportEdit{.case_id = "dtype_row_disagrees",
                 .edit =
                     [&](JsonValue &report) {
                       member(
                           element(member(device(report), "dtype_capabilities"),
                                   0U),
                           "type_present") = {.storage = false};
                     }},
      ReportEdit{.case_id = "predicate_row_disagrees",
                 .edit =
                     [](JsonValue &report) {
                       member(capability::predicate_row(report,
                                                        bf16_present_predicate),
                              "predicate_value") = {.storage = false};
                     }},
      ReportEdit{.case_id = "evidence_digest",
                 .edit =
                     [](JsonValue &report) {
                       member(member(capability::predicate_row(
                                         report, bf16_present_predicate),
                                     "evidence_reference"),
                              "evidence_sha256") = {.storage =
                                                        std::string(64U, 'f')};
                     }},
      ReportEdit{.case_id = "evidence_pointer",
                 .edit =
                     [](JsonValue &report) {
                       member(member(capability::predicate_row(
                                         report, bf16_present_predicate),
                                     "evidence_reference"),
                              "evidence_json_pointer") = {
                           .storage =
                               std::string("/dtype_predicates/1/type_present")};
                     }},
      ReportEdit{.case_id = "query_identity",
                 .edit =
                     [](JsonValue &report) {
                       member(member(capability::predicate_row(
                                         report, bf16_present_predicate),
                                     "evidence_reference"),
                              "query_id") = {
                           .storage = std::string("cpp_hip.runtime_query.x")};
                     }},
      ReportEdit{.case_id = "selftest_roster_substituted",
                 .edit =
                     [](JsonValue &report) {
                       member(member(report, "capabilities"),
                              "selftest_fixture_roster_sha256") = {
                           .storage = std::string(64U, '0')};
                     }},
      ReportEdit{.case_id = "selftest_roster_missing",
                 .edit =
                     [](JsonValue &report) {
                       auto &result = std::get<detail::JsonObject>(
                           member(report, "capabilities").storage);
                       const auto found = std::ranges::find(
                           result.names, "selftest_fixture_roster_sha256");
                       const auto ordinal = found - result.names.begin();
                       result.names.erase(found);
                       result.values.erase(result.values.begin() + ordinal);
                     }},
      ReportEdit{.case_id = "predicate_row_omitted",
                 .edit =
                     [&](JsonValue &report) {
                       auto &array =
                           std::get<JsonValue::Array>(rows(report).storage);
                       array.pop_back();
                     }},
      ReportEdit{.case_id = "predicate_rows_reordered",
                 .edit =
                     [&](JsonValue &report) {
                       auto &array =
                           std::get<JsonValue::Array>(rows(report).storage);
                       std::swap(array.front(), array.back());
                     }},
      ReportEdit{.case_id = "instruction_route_claimed",
                 .edit =
                     [&](JsonValue &report) {
                       std::get<JsonValue::Array>(
                           member(device(report), "instruction_routes").storage)
                           .push_back({.storage = detail::JsonObject{}});
                     }},
      ReportEdit{.case_id = "device_identity",
                 .edit =
                     [&](JsonValue &report) {
                       member(device(report), "device_id") = {
                           .storage = std::string("gfx1100")};
                     }},
      ReportEdit{.case_id = "unclaimed_fabricated_evidence",
                 .edit = [](JsonValue &report) {
                   member(capability::predicate_row(
                              report, "cpp_hip.rocm_hip.hipblaslt.bf16."
                                      "native_matrix_core_on_this_device"),
                          "evidence_reference") =
                       member(capability::predicate_row(report,
                                                        bf16_present_predicate),
                              "evidence_reference");
                 }}};
  // When: detail::parse_protocol_json exercises the stated case inputs.
  // Then: the reader accepts the valid report and rejects each defect.
  CHECK_NOTHROW(detail::authenticate_report(request, valid));
  for (const auto &edit : edits) {
    CAPTURE(edit.case_id);
    require_rejected(request, capability::edited(valid, edit.edit));
  }
}

TEST_CASE("Should reject capability evidence whose producer or bytes no longer "
          "match its assessment identity when given the valid evidence "
          "re-encoded with another producer identity, and a non-canonical copy "
          "of the same document") {
  // Given: the valid evidence re-encoded with another producer identity, and
  // a non-canonical copy of the same document.
  const auto request = capability::device_capabilities_request();
  const auto valid = injected_capabilities(capability::observation());
  const auto &payload = valid.outputs().front();
  auto evidence = detail::parse_protocol_json(payload.bytes());
  member(evidence,
         "producer_identity_sha256") = {.storage = std::string(64U, 'e')};
  const auto altered = detail::canonicalize_protocol_json(evidence);
  std::vector<std::byte> padded(payload.bytes().begin(), payload.bytes().end());
  padded.push_back(std::byte{' '});
  for (const auto &bytes : {altered, padded}) {
    // When: a report references the altered bytes exactly.
    const ::kamerton::artifacts::ArtifactPayload replaced(
        request.expected_outputs().front(), bytes);
    const auto &reference = replaced.reference();
    const auto result = capability::edited(
        runner::ExecutionResult(
            0U, {valid.report_bytes().begin(), valid.report_bytes().end()},
            {replaced}),
        [&](JsonValue &report) {
          auto &output = element(member(report, "outputs"), 0U);
          member(output, "byte_count") = {.storage = reference.byte_count()};
          member(output, "sha256") = {.storage = reference.sha256()};
        });
    // Then: the reader refuses it (identity, canonical bytes, or references).
    require_rejected(request, result);
  }
}

TEST_CASE(
    "Should refuse malformed dtype rows when unclaimed proof bindings vary") {
  // Given: an unclaimed matrix answer with no signed instruction proof.
  const auto request = capability::device_capabilities_request();
  const auto valid = injected_capabilities(capability::observation());
  static constexpr std::string_view identity =
      "cpp_hip.rocm_hip.hipblaslt.bf16.native_matrix_core_on_this_device";
  const auto report = detail::parse_protocol_json(valid.report_bytes());
  CHECK(capability::predicate_value(report, identity) ==
        kamerton::contracts::CapabilityAnswer::not_claimed);
  // When: the proof explanation, null evidence, answer spelling or join
  // changes.
  const std::array<ReportEdit, 5U> edits{
      ReportEdit{.case_id = "blank_proof",
                 .edit =
                     [](JsonValue &value) {
                       member(capability::predicate_row(value, identity),
                              "missing_proof")
                           .storage = std::string(" \t\r\n");
                     }},
      ReportEdit{.case_id = "wrong_spelling",
                 .edit =
                     [](JsonValue &value) {
                       member(capability::predicate_row(value, identity),
                              "predicate_value")
                           .storage = std::string("unknown");
                     }},
      ReportEdit{.case_id = "fabricated_evidence",
                 .edit =
                     [](JsonValue &value) {
                       member(capability::predicate_row(value, identity),
                              "evidence_reference")
                           .storage = detail::JsonObject{};
                     }},
      ReportEdit{.case_id = "unclaimed_target",
                 .edit =
                     [](JsonValue &value) {
                       member(capability::predicate_row(
                                  value, device_target_predicate),
                              "predicate_value")
                           .storage = std::string("not_claimed");
                     }},
      ReportEdit{.case_id = "dtype_join",
                 .edit =
                     [](JsonValue &value) {
                       auto &device = element(
                           member(member(value, "capabilities"), "device_rows"),
                           0U);
                       member(element(member(device, "dtype_capabilities"), 0U),
                              "native_matrix_core_on_this_device")
                           .storage = false;
                     }},
  };
  for (const auto &edit : edits) {
    CAPTURE(edit.case_id);
    // Then: malformed rows refuse; missing proof cannot authorize instructions.
    require_rejected(request, capability::edited(valid, edit.edit));
  }
}

} // namespace
