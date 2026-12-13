#include "private_selftest.hpp"

namespace kamerton::kokkos::runner::detail {

const ::kamerton::runner::SelftestAdmission &private_selftest_admission() {
  return private_selftest_callbacks().admission;
}

const PrivateSelftestTypes::Callbacks &private_selftest_callbacks() {
  return ::kamerton::runner::bound_selftest_callbacks<
      private_authenticated_selftest_roster_sha256,
      require_private_selftest_execution, detail::execute_common_selftest,
      detail::execute_graph_selftest, detail::execute_optimizer_selftest,
      project_private_selftest_results>();
}

} // namespace kamerton::kokkos::runner::detail
