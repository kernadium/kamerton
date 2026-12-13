#include "roof_probe/command_line.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <string_view>

#include "roof_probe/errors.hpp"

namespace kamerton::roof_probe {
namespace {

// contract: inherited standalone diagnostic defaults, not hardware capacities.
// Changing these changes default matrix work and per-buffer allocation only;
// it cannot change measured work/rates or the queried-cache admission floor.
constexpr std::uint64_t default_matrix_dimension = 4096;
constexpr std::uint64_t default_bandwidth_buffer_bytes = 268'435'456;

constexpr std::array<std::string_view, 15> allowed_options = {
    "--repository-root",
    "--evidence-root",
    "--report",
    "--session-id",
    "--device",
    "--samples",
    "--warmup-iterations",
    "--compute-iterations",
    "--compute-rows",
    "--compute-columns",
    "--compute-contraction",
    "--bandwidth-bytes",
    "--bandwidth-iterations",
    "--operand-format",
    "--output-format",
};

[[nodiscard]] std::map<std::string, std::string>
collect_arguments(const int argument_count,
                  const char *const *argument_values) {
  std::map<std::string, std::string> arguments;
  for (int argument_number = 1; argument_number < argument_count;
       argument_number += 2) {
    const std::string_view name(argument_values[argument_number]);
    if (!name.starts_with("--") || argument_number + 1 >= argument_count) {
      throw CommandLineError(
          "every roof-probe option must be a --name VALUE pair");
    }
    const std::string value(argument_values[argument_number + 1]);
    if (!arguments.emplace(std::string(name), value).second) {
      throw CommandLineError("roof-probe option is repeated: " +
                             std::string(name));
    }
  }
  return arguments;
}

void reject_unknown_arguments(
    const std::map<std::string, std::string> &arguments) {
  for (const auto &[name, value] : arguments) {
    static_cast<void>(value);
    if (std::ranges::find(allowed_options, name) == allowed_options.end()) {
      throw CommandLineError("unknown roof-probe option: " + name);
    }
  }
}

[[nodiscard]] std::string
required_value(const std::map<std::string, std::string> &arguments,
               const std::string_view name) {
  const auto position = arguments.find(std::string(name));
  if (position == arguments.end() || position->second.empty()) {
    throw CommandLineError("missing required roof-probe option: " +
                           std::string(name));
  }
  return position->second;
}

struct UnsignedOptionRange final {
  std::uint64_t default_value;
  std::uint64_t minimum;
  std::uint64_t maximum;
};

constexpr std::uint64_t maximum_rocblas_dimension =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
constexpr UnsignedOptionRange sample_range{
    .default_value = minimum_sample_count,
    .minimum = minimum_sample_count,
    .maximum = maximum_sample_count,
};
// contract: inherited diagnostic iteration bounds/defaults. Changing them
// changes the requested work/cadence, never the raw rate formula or statistic.
constexpr UnsignedOptionRange warmup_range{
    .default_value = 3,
    .minimum = 1,
    .maximum = 100,
};
constexpr UnsignedOptionRange compute_iterations_range{
    .default_value = 4,
    .minimum = 1,
    .maximum = 100'000,
};
constexpr UnsignedOptionRange bandwidth_iterations_range{
    .default_value = 32,
    .minimum = 1,
    .maximum = 100'000,
};
constexpr UnsignedOptionRange matrix_dimension_range{
    .default_value = default_matrix_dimension,
    .minimum = 1,
    .maximum = maximum_rocblas_dimension,
};
constexpr UnsignedOptionRange matrix_contraction_range{
    .default_value = default_matrix_dimension,
    .minimum = 2,
    .maximum = maximum_rocblas_dimension,
};
constexpr UnsignedOptionRange bandwidth_bytes_range{
    .default_value = default_bandwidth_buffer_bytes,
    .minimum = 1,
    .maximum = std::numeric_limits<std::uint64_t>::max(),
};
constexpr UnsignedOptionRange device_range{
    .default_value = 0,
    .minimum = 0,
    // contract: external ABI; HIP device ordinals are signed int, not GEMM
    // dimensions.
    .maximum =
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()),
};

[[nodiscard]] std::uint64_t
unsigned_value(const std::map<std::string, std::string> &arguments,
               const std::string_view name, const UnsignedOptionRange range) {
  const auto position = arguments.find(std::string(name));
  if (position == arguments.end()) {
    return range.default_value;
  }
  return hardware_limits::parse_bounded_unsigned(
      position->second, {.minimum = range.minimum, .maximum = range.maximum},
      "invalid unsigned roof-probe option: " + std::string(name));
}

void validate_session_id(const std::string_view session_id) {
  if (!hardware_limits::valid_session_id(session_id)) {
    throw CommandLineError(
        "session identifier must be one to 128 portable identity characters");
  }
}

void print_help() {
  std::cout
      << "Usage: rocm-roof-probe --repository-root PATH --evidence-root PATH "
         "--report PATH "
         "--session-id ID [options]\n"
      << "  --evidence-root PATH             pre-existing repository-confined "
         "SHA-256 store\n"
      << "  --device ORDINAL                 ROCm device ordinal (default: 0)\n"
      << "  --samples COUNT                  synchronized samples, 8..64 "
         "(default: 8)\n"
      << "  --warmup-iterations COUNT        untimed calls per probe (default: "
         "3)\n"
      << "  --compute-iterations COUNT       SGEMMs per sample (default: 4)\n"
      << "  --compute-rows COUNT             SGEMM rows (default: 4096)\n"
      << "  --compute-columns COUNT          SGEMM columns (default: 4096)\n"
      << "  --compute-contraction COUNT      SGEMM contraction (default: "
         "4096)\n"
      << "  --bandwidth-bytes COUNT          bytes in each disjoint buffer "
         "(default: 268435456)\n"
      << "  --bandwidth-iterations COUNT     copies per sample (default: 32)\n";
}

} // namespace

std::optional<CommandLineOptions>
parse_command_line(const int argument_count,
                   const char *const *argument_values) {
  if (argument_count == 2 && std::string_view(argument_values[1]) == "--help") {
    print_help();
    return std::nullopt;
  }
  const std::map<std::string, std::string> arguments =
      collect_arguments(argument_count, argument_values);
  reject_unknown_arguments(arguments);
  const std::string session_id = required_value(arguments, "--session-id");
  validate_session_id(session_id);
  ProbeSettings settings{
      .sample_count = static_cast<std::uint32_t>(
          unsigned_value(arguments, "--samples", sample_range)),
      .warmup_iterations = static_cast<std::uint32_t>(
          unsigned_value(arguments, "--warmup-iterations", warmup_range)),
      .compute_iterations_per_sample =
          static_cast<std::uint32_t>(unsigned_value(
              arguments, "--compute-iterations", compute_iterations_range)),
      .bandwidth_iterations_per_sample =
          static_cast<std::uint32_t>(unsigned_value(
              arguments, "--bandwidth-iterations", bandwidth_iterations_range)),
      .compute_dimensions =
          MatrixDimensions{
              .rows = unsigned_value(arguments, "--compute-rows",
                                     matrix_dimension_range),
              .columns = unsigned_value(arguments, "--compute-columns",
                                        matrix_dimension_range),
              .contraction = unsigned_value(arguments, "--compute-contraction",
                                            matrix_contraction_range),
          },
      .bandwidth_buffer_bytes =
          unsigned_value(arguments, "--bandwidth-bytes", bandwidth_bytes_range),
  };
  if (arguments.contains("--operand-format")) {
    settings.operand_format = arguments.at("--operand-format");
  }
  if (arguments.contains("--output-format")) {
    settings.output_format = arguments.at("--output-format");
  }
  if ((settings.operand_format != "fp32" &&
       settings.operand_format != "bf16") ||
      (settings.output_format != "fp32" && settings.output_format != "bf16") ||
      (settings.operand_format == "fp32" && settings.output_format != "fp32")) {
    throw CommandLineError("supported matrix formats: fp32/fp32, bf16/fp32, "
                           "bf16/bf16; accumulation fp32");
  }
  const std::uint64_t device =
      unsigned_value(arguments, "--device", device_range);
  return CommandLineOptions{
      .repository_root = std::filesystem::canonical(
          required_value(arguments, "--repository-root")),
      .evidence_root = required_value(arguments, "--evidence-root"),
      .report_path = required_value(arguments, "--report"),
      .session_id = session_id,
      .device_ordinal = static_cast<std::int32_t>(device),
      .settings = settings,
  };
}

} // namespace kamerton::roof_probe
