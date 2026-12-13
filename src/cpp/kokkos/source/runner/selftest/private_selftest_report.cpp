#include "private_selftest.hpp"

#include "../application/application_internal.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"

namespace kamerton::kokkos::runner::detail {

ExecutionResult compose_private_selftest_report(
    const contracts::protocol::RunnerRequest &request,
    const PrivateSelftestReportInputs &inputs) {
  return private_selftest_callbacks().compose_selected_report(
      dispatch(request) == ProtocolCommand::selftest, request, inputs,
      completed_private_selftest_result);
}

} // namespace kamerton::kokkos::runner::detail
