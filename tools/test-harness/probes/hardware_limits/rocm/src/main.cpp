#include <cstdlib>
#include <iostream>
#include <optional>
#include <utility>

#include "roof_probe/command_line.hpp"
#include "roof_probe/errors.hpp"
#include "roof_probe/evidence_bundle.hpp"
#include "roof_probe/identity.hpp"
#include "roof_probe/measurements.hpp"
#include "roof_probe/report_writer.hpp"
#include "roof_probe/types.hpp"

int main(const int argument_count, const char *const *argument_values) {
  using namespace kamerton::roof_probe;
  return kamerton::hardware_limits::run_probe_main("roof_probe_failure", [&] {
    std::optional<CommandLineOptions> options =
        parse_command_line(argument_count, argument_values);
    if (!options.has_value()) {
      return EXIT_SUCCESS;
    }
    ExecutionBinding binding = capture_execution_binding(
        options->repository_root, options->evidence_root,
        options->device_ordinal);
    // contract: inherited standalone diagnostic policy; same disjoint
    // working-set floor as the CPU DRAM roof. Query comes from the actual bound
    // device, never a guessed architecture.
    const auto bytes = options->settings.bandwidth_buffer_bytes;
    const auto cache = binding.device.l2_cache_bytes;
    if (!kamerton::hardware_limits::disjoint_cache_floor_satisfied(bytes,
                                                                   cache)) {
      throw CapabilityRefusal(
          "gpu_bandwidth_working_set_below_cache_floor",
          "two disjoint buffers must total at least four times queried L2");
    }
    const std::string measurement_binding_sha256 = measurement_binding_digest({
        .session_id = options->session_id,
        .execution_binding_sha256 = binding.sha256,
        .settings = options->settings,
    });
    ComputeMeasurement compute = measure_compute_roof(options->settings);
    BandwidthMeasurement bandwidth = measure_bandwidth_roof(options->settings);
    RoofProbeEvidence const evidence{
        .session_id = options->session_id,
        .execution_binding = std::move(binding),
        .measurement_binding_sha256 = measurement_binding_sha256,
        .compute_dimensions = options->settings.compute_dimensions,
        .bandwidth_buffer_bytes = options->settings.bandwidth_buffer_bytes,
        .compute = std::move(compute),
        .memory_bandwidth = std::move(bandwidth),
        .operand_format = options->settings.operand_format,
        .output_format = options->settings.output_format,
    };
    require_executable_evidence_unchanged(options->repository_root,
                                          evidence.execution_binding.executable,
                                          "/proc/self/exe");
    require_runtime_libraries_unchanged(evidence.execution_binding.runtime);
    write_report_atomically(options->report_path, evidence);
    std::cout << "roof_probe_report=" << options->report_path << '\n'
              << "execution_binding_sha256="
              << evidence.execution_binding.sha256 << '\n'
              << "measurement_binding_sha256="
              << evidence.measurement_binding_sha256 << '\n'
              << "compute_median_per_second="
              << evidence.compute.samples.median_per_second << '\n'
              << "bandwidth_median_bytes_per_second="
              << evidence.memory_bandwidth.samples.median_per_second << '\n';
    return EXIT_SUCCESS;
  });
}
