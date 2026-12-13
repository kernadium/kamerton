#include "doctest/doctest.h"

// Host-safe capability tests: every device observation here is injected, so
// no case opens a HIP device and file order carries no GPU constraint.

#include "capability_report_test_support.hpp"

using namespace kamerton::hip::runner::capability_report_test_support;

namespace {

TEST_CASE("Should register every device dtype kind and one target predicate "
          "per route when the capability registry is enumerated") {
  // Given: the engine-local candidate registrations.
  const auto registrations = detail::capability_registrations();
  // When: each identity is recomposed from its route, dtype and kind.
  std::string previous;
  for (const auto &registration : registrations) {
    check_registration(registration, previous);
  }
  // Then: identities bind their route, dtype and kind, ascend strictly, only
  // target/type observations and compiled false facts retain their registered
  // classes; the GPU route has three kinds per dtype plus their target
  // predicate.
  CHECK(registrations.size() == 7U);
  CHECK(std::ranges::count(
            registrations, detail::bf16_provider_route_id,
            &detail::CapabilityRegistration::provider_route_id) == 7);
  CHECK(detail::find_capability_registration(device_target_predicate) !=
        nullptr);
  CHECK(detail::find_capability_registration(
            "cpp_hip.rocm_hip.unknown_provider_a.target_identity_observed") ==
        nullptr);
  CHECK(detail::find_capability_registration("cpp_hip.unregistered") ==
        nullptr);
}

TEST_CASE("Should publish a closed exit-5 report when a registered predicate "
          "refuses") {
  // Given: the GPU capabilities request and its target refusal.
  const auto request = capability::default_capabilities_request();
  // When: the writer produces the refusal report.
  const auto result =
      runner::refusal_result(request, detail::device_target_identity_refusal());
  const auto report = detail::parse_protocol_json(result.report_bytes());
  const auto &refusal = member(report, "refusal");
  // Then: status capability_refused, no error or capabilities, the exact
  // four-field refusal, and publication accepts it without outputs.
  CHECK(result.exit_code() == 5U);
  CHECK(result.outputs().empty());
  CHECK(std::get<std::string>(member(report, "status").storage) ==
        "capability_refused");
  CHECK(detail::is_null(member(report, "error")));
  CHECK(detail::is_null(member(report, "capabilities")));
  CHECK(std::get<JsonValue::Array>(member(report, "outputs").storage).empty());
  CHECK(std::get<std::string>(
            member(refusal, "capability_predicate_id").storage) ==
        device_target_predicate);
  CHECK(std::get<std::string>(member(refusal, "reason_code").storage) ==
        "target_identity_not_observed");
  CHECK_FALSE(std::get<bool>(member(refusal, "predicate_value").storage));
  require_published(request, result);
}

TEST_CASE("Should refuse to write a refusal or an exit-5 failure when the "
          "predicate, reason or class is not registered") {
  // Given: refusals whose predicate, reason or explanation breaks the
  // registration, and a failure that claims the refusal exit.
  const auto request = capability::default_capabilities_request();
  const std::array<runner::CapabilityRefusal, 3U> refusals{
      runner::CapabilityRefusal{.reason_code = "target_identity_not_observed",
                                .explanation = "unregistered predicate",
                                .capability_predicate_id = "cpp_hip.absent"},
      runner::CapabilityRefusal{.reason_code = "dtype_not_present",
                                .explanation = "another predicate's reason",
                                .capability_predicate_id =
                                    std::string(device_target_predicate)},
      runner::CapabilityRefusal{.reason_code = "target_identity_not_observed",
                                .explanation = "",
                                .capability_predicate_id =
                                    std::string(device_target_predicate)}};
  // When: support::expect_runner_error exercises the stated case inputs.
  // Then: the writer refuses each, and failure_result keeps exit 5 out
  // of the failure class.
  for (const auto &refusal : refusals) {
    CAPTURE(refusal.explanation);
    support::expect_runner_error(
        [&] { static_cast<void>(runner::refusal_result(request, refusal)); },
        runner::RunnerErrorCode::invalid_operation_shape);
  }
  support::expect_runner_error(
      [&] {
        static_cast<void>(runner::failure_result(
            request, {.exit_code = 5U,
                      .reason_code = "target_identity_not_observed",
                      .message = "a refusal is never a failure",
                      .reached_route = std::nullopt}));
      },
      runner::RunnerErrorCode::invalid_operation_shape);
}

TEST_CASE("Should reject a refusal report when its closed shape or "
          "registration join is broken") {
  // Given: one valid refusal report and single-point defects of it.
  const auto request = capability::default_capabilities_request();
  const auto valid =
      runner::refusal_result(request, detail::device_target_identity_refusal());
  const std::array<ReportEdit, 8U> edits{
      ReportEdit{.case_id = "extra_field",
                 .edit =
                     [](JsonValue &report) {
                       auto &refusal = std::get<detail::JsonObject>(
                           member(report, "refusal").storage);
                       refusal.names.emplace_back("predicate_rows");
                       refusal.values.push_back({.storage = nullptr});
                     }},
      ReportEdit{.case_id = "missing_explanation",
                 .edit =
                     [](JsonValue &report) {
                       auto &refusal = std::get<detail::JsonObject>(
                           member(report, "refusal").storage);
                       refusal.names.erase(refusal.names.begin() + 1);
                       refusal.values.erase(refusal.values.begin() + 1);
                     }},
      ReportEdit{.case_id = "predicate_true",
                 .edit =
                     [](JsonValue &report) {
                       member(member(report, "refusal"),
                              "predicate_value") = {.storage = true};
                     }},
      ReportEdit{.case_id = "unregistered_predicate",
                 .edit =
                     [](JsonValue &report) {
                       member(member(report, "refusal"),
                              "capability_predicate_id") = {
                           .storage = std::string("cpp_hip.absent")};
                     }},
      ReportEdit{.case_id = "reason_mismatch",
                 .edit =
                     [](JsonValue &report) {
                       member(member(report, "refusal"), "reason_code") = {
                           .storage = std::string("dtype_not_present")};
                     }},
      ReportEdit{.case_id = "empty_explanation",
                 .edit =
                     [](JsonValue &report) {
                       member(member(report, "refusal"),
                              "explanation") = {.storage = std::string()};
                     }},
      ReportEdit{.case_id = "error_present",
                 .edit =
                     [](JsonValue &report) {
                       member(report,
                              "error") = {.storage = std::string("present")};
                     }},
      ReportEdit{
          .case_id = "capabilities_present", .edit = [](JsonValue &report) {
            member(report, "capabilities") = {.storage = detail::JsonObject{}};
          }}};
  // When: runner::execute_request exercises the stated case inputs.
  // Then: the reader accepts the valid report and rejects each defect.
  CHECK_NOTHROW(detail::authenticate_report(request, valid));
  for (const auto &edit : edits) {
    CAPTURE(edit.case_id);
    require_rejected(request, capability::edited(valid, edit.edit));
  }
}

TEST_CASE(
    "Should refuse without a CPU fallback when device identity is missing") {
  // Given: an injected absent GPU observation, without opening a device.
  const auto request = capability::default_capabilities_request();
  auto observed = capability::observation();
  observed.device.reset();
  // When: the existing GPU capability admission checks the observation.
  const auto refusal =
      detail::device_route_refusal(observed, capability::execution_of(request));
  // Then: the registered GPU target predicate refuses, never a host route.
  REQUIRE(refusal.has_value());
  CHECK(refusal->capability_predicate_id == device_target_predicate);
  const auto result = runner::refusal_result(request, *refusal);
  CHECK(result.exit_code() == 5U);
  CHECK(result.outputs().empty());
  require_published(request, result);
}

} // namespace
