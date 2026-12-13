#include "doctest/doctest.h"

#include "../../../source/runner/capability/capability_authentication_internal.hpp"
#include "capability_report_test_support.hpp"

using namespace kamerton::hip::runner::capability_report_test_support;

namespace {
TEST_CASE("Should reject Boolean compile-target references when a resolving "
          "producer is absent") {
  // Given: both Boolean answers in a compile-target class with no resolving
  // producer.
  detail::EvidenceContext context{};
  for (const bool answer : {false, true}) {
    const detail::JsonValue predicate{.storage = answer};
    // When: the actual reader authenticates the compile-target reference.
    // Then: it refuses before accepting a self-asserted target.
    CHECK_THROWS_WITH_AS(detail::validate_reference(
                             {},
                             {detail::CapabilityEvaluation::compile_target,
                              &predicate, "", "dtype-question"},
                             context),
                         "compile-target dtype answer lacks a resolving proof",
                         runner::RunnerError);
  }
}

TEST_CASE("Should reject CPU routes when semantic admission resolves "
          "execution") {
  // Given: unadmitted CPU route identities as negative controls.
  for (const auto dtype :
       {std::string_view{"bf16"}, std::string_view{"fp32"}}) {
    CAPTURE(dtype);
    std::string execution = support::execution_json(
        dtype, "unknown_cpu_" + std::string(dtype) + "_configuration");
    kamerton::hip::engine::test_support::replace_once(execution, "rocm_hip",
                                                      "unknown_cpu_backend");
    kamerton::hip::engine::test_support::replace_once(execution, "hipblaslt",
                                                      "unknown_cpu_provider");
    kamerton::hip::engine::test_support::replace_once(execution, "gfx1151",
                                                      "host_cpu");
    kamerton::hip::engine::test_support::replace_once(
        execution, "\"target_id\":\"gpu\"", "\"target_id\":\"cpu\"");
    const auto request = ::kamerton::contracts::protocol::parse_request(
        support::bytes(support::request_json("capabilities", false, false, "{}",
                                             execution)));
    // When: ordinary dispatch resolves an execution configuration.
    // Then: neither CPU identity can publish a capability report.
    support::expect_runner_error(
        [&] { static_cast<void>(runner::dispatch(request)); },
        runner::RunnerErrorCode::invalid_execution);
  }
}

TEST_CASE(
    "Should retain no CPU registration when the public catalog is enumerated") {
  // Given: the production capability denominator.
  const auto registrations = detail::capability_registrations();
  // When: every registration is inspected without opening a device.
  // Then: only the hipBLASLt GPU registration exists; CPU and FP32 GPU
  // predicates cannot join.
  CHECK_FALSE(registrations.empty());
  for (const auto &registration : registrations) {
    CHECK(registration.provider_route_id == detail::bf16_provider_route_id);
  }
}

TEST_CASE(
    "Should leave FP32 unclaimed when only the GPU BF16 route is admitted") {
  // Given: an injected successful BF16 GPU observation, not host evidence.
  const auto request = capability::device_capabilities_request();
  const auto result = injected_capabilities(capability::observation());
  const auto report = detail::parse_protocol_json(result.report_bytes());
  // When: the existing fixed denominator publishes all three FP32 predicates.
  // Then: no FP32 type, native matrix core or library acceleration is claimed.
  for (const auto &registration : detail::capability_registrations()) {
    if (registration.dtype == "fp32") {
      CHECK(registration.evaluation ==
            detail::CapabilityEvaluation::compile_target);
      CHECK(capability::predicate_value(report, registration.predicate_id) ==
            kamerton::contracts::CapabilityAnswer::not_claimed);
    }
  }
  check_only_bf16_and_target(report);
  require_published(request, result);
}

TEST_CASE("Should require separate executed BF16 evidence when hipBLASLt "
          "presence is evaluated") {
  // Given: an unexecuted BF16 known-answer observation is not BF16 presence.
  auto observation = capability::observation();
  observation.bf16_known_answer = {};
  CHECK(detail::dtype_predicates(observation)[0U].type_present ==
        kamerton::contracts::CapabilityAnswer::not_claimed);
  observation = capability::observation();
  // When: the BF16 known answer executes on the observed device.
  auto predicates = detail::dtype_predicates(observation);
  // Then: type/library presence is independent of native matrix qualification.
  CHECK(predicates[0U].type_present ==
        kamerton::contracts::CapabilityAnswer::proven_true);
  CHECK(predicates[0U].library_accelerated ==
        kamerton::contracts::CapabilityAnswer::proven_true);
  CHECK(predicates[0U].native_matrix_core_on_this_device ==
        kamerton::contracts::CapabilityAnswer::not_claimed);
  observation.bf16_known_answer.device_ordinal = 1U;
  predicates = detail::dtype_predicates(observation);
  CHECK(predicates[0U].type_present ==
        kamerton::contracts::CapabilityAnswer::not_claimed);
  CHECK(predicates[0U].library_accelerated ==
        kamerton::contracts::CapabilityAnswer::not_claimed);
}

TEST_CASE("Should publish BF16 capability evidence when its own vendor route "
          "known answer executes") {
  // Given: an injected vendor-route observation and a matching request.
  const auto request = capability::device_capabilities_request();
  const auto observation = capability::observation();
  // When: the existing evidence writer binds the registered provider.
  const auto result =
      detail::capability_result(request, capability::execution_of(request),
                                observation, capability::publication());
  const auto report = detail::parse_protocol_json(result.report_bytes());
  // Then: publication re-verifies independent presence/library/native facts.
  CHECK(capability::predicate_value(report, bf16_present_predicate) ==
        kamerton::contracts::CapabilityAnswer::proven_true);
  CHECK(capability::predicate_value(report, bf16_library_predicate) ==
        kamerton::contracts::CapabilityAnswer::proven_true);
  CHECK(capability::predicate_value(report,
                                    "cpp_hip.rocm_hip.hipblaslt.bf16.native_"
                                    "matrix_core_on_this_device") ==
        kamerton::contracts::CapabilityAnswer::not_claimed);
  const auto evidence =
      detail::parse_protocol_json(result.outputs().front().bytes());
  const auto &unimplemented = std::get<JsonValue::Array>(
      member(member(evidence, "compiled_route"), "unimplemented_dtype_routes")
          .storage);
  REQUIRE(unimplemented.size() == 1U);
  CHECK(std::get<std::string>(unimplemented[0U].storage) == "fp32");
  require_published(request, result);
}

TEST_CASE(
    "Should reject FP16 declarations when any recipe dtype selects them") {
  // Given: recognized FP16 tokens in each execution dtype slot.
  for (const std::string_view field : {"master_dtype", "compute_dtype",
                                       "accumulation_dtype", "storage_dtype"}) {
    auto text = support::request_json("capabilities", false, false, "{}",
                                      support::execution_json());
    const std::string_view original =
        (field == "compute_dtype" || field == "storage_dtype") ? "bf16"
                                                               : "fp32";
    const auto needle =
        "\"" + std::string(field) + "\":\"" + std::string(original) + "\"";
    kamerton::hip::engine::test_support::replace_once(
        text, needle, "\"" + std::string(field) + "\":\"fp16\"");
    const auto request =
        ::kamerton::contracts::protocol::parse_request(support::bytes(text));
    // When: ordinary dispatch handles the declaration, not a numerical kernel.
    const auto result = runner::execute_request(request, {});
    const auto report = detail::parse_protocol_json(result.report_bytes());
    // Then: exit 2, exact reason, null refusal, no route and no numerical
    // output.
    CAPTURE(field);
    CHECK(result.exit_code() == 2U);
    CHECK(result.outputs().empty());
    CHECK(detail::is_null(member(report, "refusal")));
    CHECK_NOTHROW(detail::require_exact_fields(
        detail::require_object(member(report, "error"), "error"),
        std::array{std::string_view{"reason_code"},
                   std::string_view{"message"}},
        "error"));
    CHECK(std::get<std::string>(
              member(member(report, "error"), "reason_code").storage) ==
          "fp16_not_in_training_recipe");
  }
}

} // namespace
