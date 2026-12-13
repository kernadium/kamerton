#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "../../../source/runner/capability/capability_registry.hpp"
#include "../../../source/runner/capability/capability_route.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../runner_test_support.hpp"
#include "capability_test_support.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/hip/runner/publication.hpp"

namespace kamerton::hip::runner::capability_report_test_support {

namespace runner = kamerton::hip::runner;

namespace detail = runner::detail;

namespace support = runner::test_support;

namespace capability = runner::capability_test_support;

using capability::element;

using capability::member;

using detail::JsonValue;

inline constexpr std::string_view device_target_predicate =
    "cpp_hip.rocm_hip.hipblaslt.target_identity_observed";

inline constexpr std::string_view bf16_present_predicate =
    "cpp_hip.rocm_hip.hipblaslt.bf16.type_present";

inline constexpr std::string_view bf16_library_predicate =
    "cpp_hip.rocm_hip.hipblaslt.bf16.library_accelerated";

inline void
require_published(const ::kamerton::contracts::protocol::RunnerRequest &request,
                  const runner::ExecutionResult &result) {
  support::MemoryWriter writer;
  const ::kamerton::artifacts::PublicationPlan plan(
      request, {.request_directory = "/capabilities",
                .report_destination = "/capabilities/outputs/report.json"});
  const auto receipt = runner::publish_artifacts(plan, result, writer);
  CHECK(receipt.artifacts().size() == result.outputs().size() + 1U);
}

inline void
require_rejected(const ::kamerton::contracts::protocol::RunnerRequest &request,
                 const runner::ExecutionResult &result) {
  support::expect_runner_error(
      [&] { detail::authenticate_report(request, result); },
      runner::RunnerErrorCode::output_set_mismatch);
}

[[nodiscard]] inline std::string
composed_identity(const detail::CapabilityRegistration &registration) {
  return std::string(registration.provider_route_id) +
         (registration.dtype.empty() ? ""
                                     : "." + std::string(registration.dtype)) +
         "." + std::string(registration.predicate_kind);
}

/** Identity composition, execution order and evaluation class of one row. */
inline void
check_registration(const detail::CapabilityRegistration &registration,
                   std::string &previous) {
  CAPTURE(registration.predicate_id);
  CHECK(registration.predicate_id == composed_identity(registration));
  CHECK(std::string(registration.predicate_id) > previous);
  previous = registration.predicate_id;
  CHECK((registration.evaluation ==
         detail::CapabilityEvaluation::compile_target) ==
        (registration.predicate_kind == detail::native_matrix_core_kind ||
         (registration.provider_route_id == detail::bf16_provider_route_id &&
          registration.dtype == "fp32")));
}

struct ReportEdit final {
  std::string_view case_id;
  std::function<void(JsonValue &)> edit;
};

struct ObservationRow final {
  std::string_view case_id;
  std::function<void(detail::DeviceRouteObservation &)> change;
  /** Empty when every refusal-governing predicate holds. */
  std::string_view refused_predicate;
};

/** The row's observation refuses under its first false predicate, with the
 * registered reason, or not at all. */
inline void check_refusal(
    const ObservationRow &row,
    const kamerton::configuration::ExecutionConfiguration &execution) {
  CAPTURE(row.case_id);
  auto observed = capability::observation();
  row.change(observed);
  const auto refusal = detail::device_route_refusal(observed, execution);
  const auto *registration =
      detail::find_capability_registration(row.refused_predicate);
  const bool as_expected =
      row.refused_predicate.empty()
          ? !refusal.has_value()
          : refusal.has_value() && registration != nullptr &&
                refusal->capability_predicate_id == row.refused_predicate &&
                refusal->reason_code == registration->unsupported_reason_code;
  CHECK(as_expected);
}

/** Only bf16 presence/library and the observed target identity are true. */
inline void check_only_bf16_and_target(const JsonValue &report) {
  for (const auto &registration : detail::capability_registrations()) {
    CAPTURE(registration.predicate_id);
    const bool expected =
        registration.predicate_id == device_target_predicate ||
        registration.predicate_id == bf16_present_predicate ||
        registration.predicate_id == bf16_library_predicate;
    CHECK(capability::predicate_value(report, registration.predicate_id) ==
          (expected ? kamerton::contracts::CapabilityAnswer::proven_true
                    : kamerton::contracts::CapabilityAnswer::not_claimed));
  }
}

[[nodiscard]] inline runner::ExecutionResult
injected_capabilities(const detail::DeviceRouteObservation &observed) {
  const auto request = capability::device_capabilities_request();
  return detail::capability_result(request, capability::execution_of(request),
                                   observed, capability::publication());
}

} // namespace kamerton::hip::runner::capability_report_test_support
