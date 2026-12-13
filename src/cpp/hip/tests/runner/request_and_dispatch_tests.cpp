#include "doctest/doctest.h"

#include <array>
#include <ranges>
#include <string>
#include <string_view>

#include "../../../test/test_assertion_support.hpp"
#include "../../source/backend/hip_device/hip_execution_routes.hpp"
#include "../../source/runner/runner_internal.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "runner_test_support.hpp"

namespace runner = kamerton::hip::runner;
namespace support = kamerton::hip::runner::test_support;
namespace configuration = kamerton::configuration;

TEST_CASE("Should retain the declared HIP target when the engine route table "
          "names its BF16 provider") {
  // Given: engine-owned declarations, not a query or a new device route.
  const auto &table = kamerton::hip::backend::detail::hip_execution_routes;
  // When: the shared target and driver choice are read.
  // Then: the admitted BF16 route retains its exact identity.
  CHECK(table.engine_id == "cpp_hip");
  CHECK(table.backend_id == "rocm_hip");
  CHECK(table.target_id == "gpu");
  CHECK(table.device_id == "gfx1151");
  CHECK(table.compile_target == "gfx1151");
  CHECK(table.master_dtype == "fp32");
  CHECK(table.accumulation_dtype == "fp32");
  CHECK(table.materialization_permission == "forbid");
  REQUIRE(table.routes().size() == 1U);
  CHECK(table.bf16.configuration_id == "cpp_hip_rocm_gfx1151_bf16");
  CHECK(table.bf16.provider_id == "hipblaslt");
  CHECK(table.bf16.provider_route_id == "cpp_hip.rocm_hip.hipblaslt");
  CHECK(table.bf16.compute_dtype == "bf16");
  CHECK(table.bf16.compute_data_type == configuration::NumericDataType::bf16);
}

TEST_CASE("Should refuse a foreign HIP device when only feature suffixes may "
          "extend the requested architecture") {
  // Given: exact, suffixed, foreign and host identities, without opening HIP.
  struct DeviceCase final {
    std::string_view case_id;
    std::string_view architecture;
    bool matches;
  };
  const std::array cases{
      DeviceCase{"exact-device", "gfx1151", true},
      DeviceCase{"device-features", "gfx1151:sramecc+:xnack-", true},
      DeviceCase{"foreign-device", "gfx1100", false},
      DeviceCase{"shared-prefix", "gfx11510", false},
      DeviceCase{"host-is-not-device", "host_cpu", false},
      DeviceCase{"missing-device", "", false},
  };
  // When: capability and ordinary startup use the same identity predicate.
  // Then: a prefix collision or a CPU identity cannot become a GPU fallback.
  for (const auto &row : cases) {
    CAPTURE(row.case_id);
    CHECK(kamerton::hip::backend::detail::hip_device_identity_matches(
              row.architecture, "gfx1151") == row.matches);
  }
}

TEST_CASE("Should retain complete mode-less HIP routes when route "
          "declarations resolve") {
  namespace wire = kamerton::contracts::protocol::detail;
  // Given: the build-owned HIP route catalog, without hardware observations.
  // When: the actual build-owned catalog passes ordinary admission.
  const auto routes =
      kamerton::hip::runner::detail::declared_execution_routes();
  REQUIRE(routes.size() == 1U);
  for (const auto &route : routes) {
    const auto execution = wire::parse_requested_execution(route);
    // Then: no mode alias remains; provider and numeric profile stay separate.
    CHECK(wire::require_object(route, "execution").names.size() == 11U);
    CHECK(execution.target().configuration_id == "cpp_hip_rocm_gfx1151_bf16");
    CHECK(execution.target().provider_id == "hipblaslt");
  }
}

TEST_CASE("Should retain every closed runner error identity when contract "
          "values are shared") {
  // Given: the original engine enum-to-wire identities, independent of the
  // table.
  // When: each engine error and out-of-registry ordinal cross the error
  // boundary.
  // Then: enum ordinals, exact wire identities, and out-of-registry refusal are
  // retained.
  CHECK_NOTHROW((kamerton::test::verify_closed_runner_error_identities<
                 runner::RunnerErrorCode, runner::RunnerError>(
      [](runner::RunnerErrorCode code) { return runner::identifier(code); })));
}

TEST_CASE(
    "Should select every ordinary route when exact execution is requested") {
  // Given: the complete frozen ordinary-verb denominator.
  constexpr std::array<std::string_view, 12U> verbs{"capabilities",
                                                    "init",
                                                    "forward",
                                                    "backward",
                                                    "backward-from-cache",
                                                    "apply-optimizer",
                                                    "train-step",
                                                    "train",
                                                    "inspect",
                                                    "reset-neurons",
                                                    "dump-activations",
                                                    "selftest"};

  // When: every request is admitted against the exact C++ HIP BF16 route.
  for (const std::string_view candidate : verbs) {
    const ::kamerton::contracts::protocol::RunnerRequest request =
        support::valid_request(candidate);
    const runner::DispatchSelection selected = runner::dispatch(request);
    // Then: every route is reached once without execution substitution.
    CHECK(::kamerton::runner::protocol_verb(selected.route()) == candidate);
    CHECK(selected.route_id() == "cpp_hip." + std::string(candidate));
  }
}

TEST_CASE("Should refuse unknown verbs when dispatch receives an unregistered "
          "command") {
  // Given: unknown verb spellings.
  for (const std::string_view candidate :
       {"unknown_verb_a", "unknown-verb-b", "unknown_verb_c"}) {
    CAPTURE(candidate);
    // When: ordinary dispatch admits the requested verb.
    // Then: every unknown verb spelling receives the exact unsupported-verb
    // refusal.
    support::expect_runner_error(
        [&] {
          static_cast<void>(
              runner::dispatch(support::valid_request(candidate)));
        },
        runner::RunnerErrorCode::unsupported_verb);
  }
}

namespace {

void require_refused_execution(const std::string &execution,
                               const char *expected_message) {
  const ::kamerton::contracts::protocol::RunnerRequest request =
      ::kamerton::contracts::protocol::parse_request(support::bytes(
          support::request_json("forward", false, false, "{}", execution)));
  CHECK_THROWS_WITH_AS(static_cast<void>(runner::dispatch(request)),
                       expected_message, runner::RunnerError);
  support::expect_runner_error(
      [&] { static_cast<void>(runner::dispatch(request)); },
      runner::RunnerErrorCode::invalid_execution);
  const auto result = runner::execute_request(request, {});
  CHECK(result.exit_code() == 2U);
  CHECK(result.outputs().empty());
}

} // namespace

TEST_CASE("Should refuse an unknown GPU BF16 provider when only hipBLASLt is "
          "declared") {
  // Given: an unsupported BF16 provider execution identity.
  const std::string execution = support::execution_json(
      "bf16", "cpp_hip_rocm_gfx1151_bf16", "unknown_provider_a");
  // When: semantic dispatch attempts to resolve the unknown provider.
  // Then: no silent scalar fallback or unknown provider is resolved.
  require_refused_execution(
      execution, "provider_id is not an admitted execution identity");
}

TEST_CASE("Should refuse GPU FP32 when only the BF16 vendor route is "
          "declared") {
  // Given: an unadmitted FP32 GPU execution identity.
  const std::string execution = support::hip_execution_json(false);
  // When: semantic dispatch attempts to resolve the FP32 configuration.
  // Then: GPU FP32 fails closed with invalid_execution and zero outputs.
  require_refused_execution(
      execution, "configuration_id is not an admitted execution identity");
}

TEST_CASE("Should resolve BF16 exactly when hipBLASLt is selected") {
  // Given: the hipBLASLt provider identity retains FP32 masters and
  // accumulation.
  const auto execution = support::execution_json();
  const auto request =
      ::kamerton::contracts::protocol::parse_request(support::bytes(
          support::request_json("selftest", false, false, "{}", execution)));
  // When: semantic dispatch resolves the exact closed provider profile.
  const auto selected = runner::dispatch(request);
  // Then: no FP32 or unknown-provider substitution is admitted.
  CHECK(selected.execution().target().provider_id == "hipblaslt");
  CHECK(selected.execution().data_types().compute ==
        configuration::NumericDataType::bf16);
  CHECK(selected.execution().data_types().master ==
        configuration::NumericDataType::fp32);
  CHECK(selected.execution().data_types().accumulation ==
        configuration::NumericDataType::fp32);
}

TEST_CASE("Should refuse dispatch when substitution permission is requested") {
  // Given: a valid envelope that permits execution substitution.
  const ::kamerton::contracts::protocol::RunnerRequest request =
      ::kamerton::contracts::protocol::parse_request(
          support::bytes(support::request_json("forward", false, true)));

  // When: exact-route semantic admission is attempted.
  // Then: the request receives the stable no-substitution refusal.
  support::expect_runner_error(
      [&] { static_cast<void>(runner::dispatch(request)); },
      runner::RunnerErrorCode::substitution_not_allowed);
}
