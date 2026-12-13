#include "cpu_roof_probe/command_line.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>

#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/identity.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

constexpr std::string_view usage =
    "usage: cpu-roof-probe --session ID --repository-root PATH --executable "
    "PATH "
    "--report PATH --evidence-root PATH --blas-library PATH --cpus LIST "
    "--threads N --warmup N "
    "--temperature-sensor PATH "
    "--samples N "
    "--compute-iterations N --bandwidth-iterations N --matrix-rows N "
    "--matrix-columns N "
    "--matrix-contraction N --buffer-bytes N [--operand-format fp32|bf16]";

constexpr std::array<std::string_view, 18> allowed_options = {
    "--operand-format",
    "--bandwidth-iterations",
    "--blas-library",
    "--buffer-bytes",
    "--compute-iterations",
    "--cpus",
    "--evidence-root",
    "--executable",
    "--matrix-columns",
    "--matrix-contraction",
    "--matrix-rows",
    "--report",
    "--repository-root",
    "--samples",
    "--session",
    "--temperature-sensor",
    "--threads",
    "--warmup",
};

[[nodiscard]] std::uint64_t
parse_unsigned(const std::map<std::string, std::string> &options,
               const std::string &option) {
  return hardware_limits::parse_bounded_unsigned(
      options.at(option),
      {.minimum = 1U, .maximum = std::numeric_limits<std::uint64_t>::max()},
      option + " must be a positive decimal integer");
}

[[nodiscard]] std::uint32_t
parse_unsigned_32(const std::map<std::string, std::string> &options,
                  const std::string &name) {
  const std::uint64_t value = parse_unsigned(options, name);
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw CommandLineError(name + " exceeds the unsigned 32-bit range");
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::map<std::string, std::string>
collect_options(const int argument_count, const char *const *argument_values) {
  std::map<std::string, std::string> result;
  for (int index = 1; index < argument_count; index += 2) {
    if (index + 1 >= argument_count) {
      throw CommandLineError("every CPU-roof option requires one value");
    }
    const std::string name(argument_values[index]);
    if (std::ranges::find(allowed_options, name) == allowed_options.end()) {
      throw CommandLineError("unknown CPU-roof option: " + name);
    }
    if (!result.emplace(name, argument_values[index + 1]).second) {
      throw CommandLineError("duplicate CPU-roof option: " + name);
    }
  }
  result.try_emplace("--operand-format", "fp32");
  if (result.size() != allowed_options.size()) {
    throw CommandLineError("all CPU-roof measurement options are required");
  }
  return result;
}

void validate_settings(const ProbeSettings &settings) {
  if (settings.operand_format != "fp32" && settings.operand_format != "bf16") {
    throw CommandLineError(
        "CPU matrix operands must be fp32 or bf16; no substitute is permitted");
  }
  if (!hardware_limits::valid_session_id(settings.session_id)) {
    throw CommandLineError(
        "session identifier must be one to 128 portable identity characters");
  }
  if (settings.sample_count < minimum_sample_count ||
      settings.sample_count > maximum_sample_count) {
    throw CommandLineError(
        "CPU roof requires between eight and sixty-four measured samples");
  }
  if (settings.thread_count != settings.selected_cpus.size()) {
    throw CommandLineError(
        "thread count must equal the number of explicitly selected CPUs");
  }
  constexpr std::uint64_t maximum_blas_dimension =
      static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  for (const std::uint64_t dimension : {
           settings.matrix.rows,
           settings.matrix.columns,
           settings.matrix.contraction,
       }) {
    if (dimension > maximum_blas_dimension) {
      throw CommandLineError(
          "matrix dimension exceeds the CBLAS signed-integer range");
    }
  }
  // contract: inherited standalone diagnostic policy; fixed allocation
  // alignment required by this diagnostic, not an asserted OS page size (the
  // actual page topology is reported separately).
  constexpr std::uint64_t memory_alignment = 4096;
  if (settings.buffer_bytes % memory_alignment != 0) {
    throw CommandLineError(
        "buffer byte count must be a positive multiple of 4096");
  }
  if (!std::in_range<std::int64_t>(settings.buffer_bytes) ||
      !std::in_range<std::size_t>(settings.buffer_bytes)) {
    throw CommandLineError(
        "buffer byte count exceeds the addressable signed loop range");
  }
}

} // namespace

std::optional<ProbeSettings>
parse_command_line(const int argument_count,
                   const char *const *argument_values) {
  if (argument_count == 2 && std::string_view(argument_values[1]) == "--help") {
    std::cout << usage << '\n';
    return std::nullopt;
  }
  if (argument_count < 2 || argument_count % 2 == 0) {
    throw CommandLineError(std::string(usage));
  }
  const std::map<std::string, std::string> options =
      collect_options(argument_count, argument_values);
  ProbeSettings settings{
      .session_id = options.at("--session"),
      .repository_root = options.at("--repository-root"),
      .executable_path = options.at("--executable"),
      .report_path = options.at("--report"),
      .evidence_root = options.at("--evidence-root"),
      .blas_library_path = options.at("--blas-library"),
      .temperature_sensor_path = options.at("--temperature-sensor"),
      .selected_cpus = parse_cpu_list(options.at("--cpus")),
      .thread_count = parse_unsigned_32(options, "--threads"),
      .warmup_iterations = parse_unsigned_32(options, "--warmup"),
      .sample_count = parse_unsigned_32(options, "--samples"),
      .compute_iterations_per_sample =
          parse_unsigned_32(options, "--compute-iterations"),
      .bandwidth_iterations_per_sample =
          parse_unsigned_32(options, "--bandwidth-iterations"),
      .matrix =
          MatrixDimensions{
              .rows = parse_unsigned(options, "--matrix-rows"),
              .columns = parse_unsigned(options, "--matrix-columns"),
              .contraction = parse_unsigned(options, "--matrix-contraction"),
          },
      .buffer_bytes = parse_unsigned(options, "--buffer-bytes"),
      .operand_format = options.at("--operand-format"),
  };
  validate_settings(settings);
  return settings;
}

} // namespace kamerton::cpu_roof_probe
