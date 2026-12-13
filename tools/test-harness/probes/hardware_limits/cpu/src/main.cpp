#include <iostream>
#include <optional>
#include <utility>

#include "cpu_roof_probe/command_line.hpp"
#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/evidence_bundle.hpp"
#include "cpu_roof_probe/fitness.hpp"
#include "cpu_roof_probe/identity.hpp"
#include "cpu_roof_probe/measurements.hpp"
#include "cpu_roof_probe/report.hpp"
#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

void require_stable_machine_policy(const MachineState &before,
                                   const MachineState &after) {
  if (before.process_affinity_cpu_list != after.process_affinity_cpu_list ||
      before.frequencies.size() != after.frequencies.size()) {
    throw ProbeError(
        "CPU affinity or frequency inventory changed during the roof session");
  }
  for (std::size_t index = 0; index < before.frequencies.size(); ++index) {
    const CpuFrequencyState &earlier = before.frequencies[index];
    const CpuFrequencyState &later = after.frequencies[index];
    if (earlier.cpu != later.cpu || earlier.governor != later.governor ||
        earlier.energy_performance_preference !=
            later.energy_performance_preference ||
        earlier.scaling_min_frequency_khz != later.scaling_min_frequency_khz ||
        earlier.scaling_max_frequency_khz != later.scaling_max_frequency_khz) {
      throw ProbeError("CPU governor, EPP, or configured frequency bounds "
                       "changed during session");
    }
  }
}

} // namespace
} // namespace kamerton::cpu_roof_probe

int main(const int argument_count, char **argument_values) {
  using namespace kamerton::cpu_roof_probe;
  return kamerton::hardware_limits::run_probe_main(
      "cpu_roof_probe_failure", [&] {
        const std::optional<ProbeSettings> parsed = [&] {
          try {
            return parse_command_line(argument_count, argument_values);
          } catch (const ProbeError &error) {
            throw CommandLineError(error.what());
          }
        }();
        if (!parsed.has_value()) {
          return 0;
        }
        const ProbeSettings &settings = *parsed;
        prepare_evidence_store(settings);
        ExecutableIdentity executable = collect_executable_identity(settings);
        bind_process_to_cpus(settings.selected_cpus);
        configure_thread_runtime(settings);
        FitnessEvidence fitness = collect_sustained_fitness_preflight(settings);
        const MachineState before =
            collect_machine_state(settings.selected_cpus);
        const CpuIdentity cpu = collect_cpu_identity(settings);
        RuntimeIdentity runtime{};
        ComputeMeasurement compute = measure_compute(settings, runtime);
        BandwidthMeasurement bandwidth =
            measure_memory_bandwidth(settings, cpu);
        bind_process_to_cpus(settings.selected_cpus);
        const MachineState after =
            collect_machine_state(settings.selected_cpus);
        collect_fitness_postflight(fitness);
        require_stable_machine_policy(before, after);
        ExecutionBinding binding = collect_execution_binding(
            settings, cpu, std::move(executable), std::move(runtime));
        require_unchanged_origin_receipts(binding);
        RoofProbeEvidence evidence{
            .session_id = settings.session_id,
            .execution_binding = std::move(binding),
            .measurement_binding_sha256 = "",
            .before = before,
            .after = after,
            .fitness = std::move(fitness),
            .settings = settings,
            .compute = std::move(compute),
            .bandwidth = std::move(bandwidth),
        };
        evidence.measurement_binding_sha256 =
            measurement_binding_digest(evidence);
        write_report_atomically(settings.report_path, evidence);
        std::cout << "cpu_roof_probe_report=" << settings.report_path << '\n'
                  << "compute_median_per_second="
                  << evidence.compute.samples.median_per_second << '\n'
                  << "bandwidth_median_bytes_per_second="
                  << evidence.bandwidth.samples.median_per_second << '\n';
        return 0;
      });
}
