#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "kamerton/artifacts/selftest_result.hpp"
#include "kamerton/contracts/protocol/tolerance_result.hpp"
#include "kamerton/runner/selftest.hpp"

#include "kamerton/kokkos/runner/application.hpp"

#include "common_selftest_execution.hpp"
#include "graph_selftest_execution.hpp"
#include "optimizer_selftest_execution.hpp"

namespace kamerton::kokkos::runner::detail {

using PrivateSelftestTypes =
    ::kamerton::runner::EngineSelftestTypes<GraphSelftestObservations,
                                            OptimizerApplyObservation>;
using PrivateSelftestDriver = PrivateSelftestTypes::Driver;
using PrivateSelftestResult = PrivateSelftestTypes::Result;
using PrivateSelftestReportInputs = PrivateSelftestTypes::ReportInputs;

[[nodiscard]] PrivateSelftestTypes::Projector project_private_selftest_results;

/** Kokkos's own dispatch decision and protocol-result completion around the
 * family's settled PROTOCOL-001 report composition. */
[[nodiscard]] ExecutionResult compose_private_selftest_report(
    const contracts::protocol::RunnerRequest &request,
    const PrivateSelftestReportInputs &inputs);

[[nodiscard]] const ::kamerton::runner::SelftestAdmission &
private_selftest_admission();

[[nodiscard]] const PrivateSelftestTypes::Callbacks &
private_selftest_callbacks();

} // namespace kamerton::kokkos::runner::detail
