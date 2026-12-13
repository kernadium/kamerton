#include <span>
#include <string_view>

#include "kamerton/hip/runner/process.hpp"
#include "kamerton/runner/protocol_command.hpp"

// Rule: misc-const-correctness
// Reason: Preserve the standard entry-point type.
// Owner: CPP HIP
// NOLINTNEXTLINE(misc-const-correctness)
int main(int argc, char **argv) {
  return kamerton::runner::run_main_process(
      argc, argv,
      [](std::string_view, std::span<const std::string_view> arguments) {
        return kamerton::hip::runner::run_process(arguments);
      });
}
