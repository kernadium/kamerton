#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "kamerton/artifacts/selftest_result.hpp"
#include "kamerton/contracts/protocol/tolerance_result.hpp"
#include "kamerton/runner/selftest.hpp"

#include "kamerton/hip/runner/application.hpp"

#include "common_selftest_execution.hpp"
#include "graph_selftest_execution.hpp"
#include "optimizer_selftest_execution.hpp"

namespace kamerton::hip::runner::detail {

using PrivateSelftestTypes =
    ::kamerton::runner::EngineSelftestTypes<GraphSelftestObservations,
                                            OptimizerApplyObservation>;
using PrivateSelftestDriver = PrivateSelftestTypes::Driver;
using PrivateSelftestResult = PrivateSelftestTypes::Result;

[[nodiscard]] PrivateSelftestTypes::Projector project_private_selftest_results;

[[nodiscard]] const ::kamerton::runner::SelftestAdmission &
private_selftest_admission();

[[nodiscard]] const PrivateSelftestTypes::Callbacks &
private_selftest_callbacks();

} // namespace kamerton::hip::runner::detail
