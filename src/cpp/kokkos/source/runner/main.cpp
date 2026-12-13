#include "kamerton/kokkos/runner/process.hpp"
#include "kamerton/runner/protocol_command.hpp"

// Rule: misc-const-correctness
// Reason: Preserve the standard entry-point type.
// Owner: CPP Kokkos
// NOLINTNEXTLINE(misc-const-correctness)
int main(int argc, char **argv) {
  return kamerton::runner::run_main_process(
      argc, argv, kamerton::kokkos::runner::run_process);
}
