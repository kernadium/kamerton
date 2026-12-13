#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <concepts>
#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/common_selftest_test_support.hpp"
#include "../../../test/doctest/error_support.hpp"
#include "../../../test/process_test_support.hpp"
#include "../../source/engine/runtime_capability.hpp"
#include "../../source/runner/selftest/common_selftest_execution.hpp"
#include "../../source/runner/training/training_residency.hpp"
#include "diagnostics_internal.hpp"
#include "diagnostics_test_support.hpp"
#include "kamerton/diagnostics/error.hpp"
#include "kamerton/diagnostics/inspection.hpp"
#include "kamerton/diagnostics/reset_plan.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/runner/diagnostic_snapshot.hpp"

namespace diagnostics = kamerton::diagnostics;
namespace engine = kamerton::kokkos::engine;
namespace runner = kamerton::kokkos::runner;
namespace support = kamerton::diagnostics::test_support;

namespace {

TEST_CASE("Should execute retained initialization answers when the actual "
          "Kokkos resident initializer owns the private selftest") {
  // Given: the selected neutral initialization fixture and independent bytes.
  namespace protocol = kamerton::contracts::protocol;
  namespace wire = protocol::detail;
  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(".");
  const auto residency = runner::detail::proposed_training_state_residency();
  const auto &rows = wire::require_array(residency, "proposal routes");
  REQUIRE(rows.size() == 2U);
  for (const auto &row : rows) {
    const auto &route = wire::required(wire::require_object(row, "row"),
                                       "resolved_execution", "row");
    for (const auto &fixture : fixtures) {
      if (fixture.input.reference().name() != "initialization_kat") {
        continue;
      }
      // When: actual production initialization allocates resident parameters.
      const auto observed = runner::detail::execute_common_selftest(
          fixture.input.bytes(), fixture.input.reference(),
          fixture.dependencies, route);
      const auto execution = wire::parse_requested_execution(route);
      const auto directory = kamerton::test::process::case_directory(
          "private-kokkos-initialization-" + execution.data_types().compute);
      kamerton::test::process::write_fixture(directory / "parameters.tp",
                                             observed);
      std::cout << "private Kokkos initialization observations=" << directory
                << '\n';
      // Then: the requested final readback is the independent retained answer.
      CHECK(observed == fixture.expected);
    }
  }
}

static_assert(!std::copy_constructible<runner::EngineSnapshot>);

using FixedPolicy = support::OneCoordinatePolicy;

template <typename Operation>
void require_diagnostic_error(Operation &&operation,
                              diagnostics::DiagnosticErrorCode expected) {
  ::kamerton::test::require_doctest_error_code<diagnostics::DiagnosticError>(
      std::forward<Operation>(operation), expected,
      "Kokkos diagnostic snapshot did not return the expected refusal",
      [expected](const diagnostics::DiagnosticError &error) {
        CAPTURE(static_cast<unsigned int>(expected));
        CAPTURE(static_cast<unsigned int>(error.code()));
      });
}

TEST_CASE("Should inspect actual resident state when an owned Kokkos snapshot "
          "is captured") {
  // Given: one admitted configuration and one actual resident parameter
  // generation whose reference identity is captured through engine state.
  const auto configuration = support::diagnostic_configuration();
  std::string expected_generation;
  std::string expected_snapshot;
  std::unique_ptr<runner::EngineSnapshot> snapshot;
  {
    engine::InitializedEngine initialized = engine::initialize(
        configuration, kamerton::configuration::test_support::initialization());
    const engine::EngineStateDump reference = engine::dump_state(initialized);
    const auto directory = kamerton::test::process::case_directory(
        "private-kokkos-diagnostic-snapshot");
    kamerton::test::process::write_fixture(directory / "parameters.tp",
                                           reference.bytes());
    std::cout << "private Kokkos diagnostic snapshot observations=" << directory
              << '\n';
    expected_generation =
        reference.artifact().parameter_generation_identity().value();
    expected_snapshot = reference.artifact().sha256();

    // When: the cpp_kokkos adapter crosses the explicit diagnostic readback
    // boundary.
    snapshot =
        std::make_unique<runner::EngineSnapshot>(configuration, initialized);
    REQUIRE(snapshot->parameter(0U) != nullptr);
    CHECK(snapshot->parameter(0U)->size() > 0U);
  }

  // Then: the snapshot owns its evidence beyond the live engine, and the
  // shared operation observes actual Kokkos parameters under exact identities.
  CHECK(snapshot->configuration_sha256() ==
        configuration.configuration_sha256());
  CHECK(snapshot->parameter_generation_id() == expected_generation);
  CHECK(snapshot->snapshot_identity_sha256() == expected_snapshot);
  const diagnostics::DiagnosticInspection inspection =
      diagnostics::inspect(configuration, *snapshot);
  const diagnostics::DiagnosticInspection repeated =
      diagnostics::inspect(configuration, *snapshot);
  const std::string expected_combined_snapshot =
      diagnostics::detail::snapshot_identity(
          configuration.configuration_sha256(), expected_snapshot,
          std::nullopt);
  CHECK(inspection.configuration_sha256() ==
        configuration.configuration_sha256());
  CHECK(inspection.snapshot_identity_sha256() == expected_combined_snapshot);
  CHECK(inspection.inspection_identity_sha256() ==
        repeated.inspection_identity_sha256());
  const diagnostics::DiagnosticMetric &weight_norm =
      support::metric(inspection, "per_layer:0", "weight_norm");
  REQUIRE(weight_norm.disposition() ==
          diagnostics::DiagnosticEvidenceDisposition::observed);
  REQUIRE(weight_norm.raw_numbers().has_value());
  REQUIRE(weight_norm.raw_numbers()->size() == 1U);
  CHECK(std::get<double>(weight_norm.raw_numbers()->front()) > 0.0);
  REQUIRE(weight_norm.provenance().has_value());
  CHECK(weight_norm.provenance()->identity_sha256() == expected_snapshot);

  // And: the real inspection result is directly consumable by the shared
  // advisory planner without an cpp_kokkos counting wrapper.
  const FixedPolicy policy;
  const diagnostics::DiagnosticResetPlan plan =
      diagnostics::propose_reset_plan(inspection, policy);
  REQUIRE(plan.selections().size() == 1U);
  CHECK(plan.selections().front() ==
        diagnostics::DiagnosticNeuronCoordinate(0U, 0U));
  CHECK(plan.inspection_identity_sha256() ==
        inspection.inspection_identity_sha256());
}

TEST_CASE(
    "Should refuse snapshot publication when the model authority is foreign") {
  // Given: a live engine and another authenticated same-family configuration
  // with a different GRAPH-001 inventory.
  const auto configuration = support::diagnostic_configuration();
  const auto foreign = support::diagnostic_configuration(3U, 3U);
  engine::InitializedEngine initialized = engine::initialize(
      configuration, kamerton::configuration::test_support::initialization());
  const std::string generation =
      initialized.parameter_generation_identity().value();

  // When: run exercises the stated case inputs.
  // Then: model authentication wins and leaves the live state unchanged.
  require_diagnostic_error(
      [&] { static_cast<void>(runner::EngineSnapshot(foreign, initialized)); },
      diagnostics::DiagnosticErrorCode::engine_configuration_mismatch);
  CHECK(initialized.parameter_generation_identity().value() == generation);
}

} // namespace

int main(int argument_count, char **argument_values) {
  Kokkos::ScopeGuard kokkos_scope;
  const auto runtime =
      kamerton::kokkos::engine::detail::query_runtime_capability();
  std::cout << "private Kokkos runtime ordinal=" << runtime.device_ordinal
            << " architecture=" << runtime.runtime_architecture
            << " name=" << runtime.device_name
            << " HIP runtime=" << runtime.hip_runtime_version
            << " HIP driver=" << runtime.hip_driver_version
            << " Kokkos=" << runtime.kokkos_version << '\n';
  doctest::Context context(argument_count, argument_values);
  return context.run();
}
