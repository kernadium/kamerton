#include "private_selftest.hpp"

#include "../runner_internal.hpp"

namespace kamerton::hip::runner::detail {

const ::kamerton::runner::SelftestAdmission &private_selftest_admission() {
  return private_selftest_callbacks().admission;
}

const PrivateSelftestTypes::Callbacks &private_selftest_callbacks() {
  return ::kamerton::runner::bound_selftest_callbacks<
      authenticated_selftest_roster_sha256, require_private_selftest_execution,
      detail::execute_common_selftest, detail::execute_graph_selftest,
      detail::execute_optimizer_selftest, project_private_selftest_results>();
}

} // namespace kamerton::hip::runner::detail
