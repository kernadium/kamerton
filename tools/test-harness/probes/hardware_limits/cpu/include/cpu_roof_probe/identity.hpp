#pragma once

#include <string>

#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

[[nodiscard]] std::string
format_cpu_list(const std::vector<std::uint32_t> &cpus);
[[nodiscard]] std::vector<std::uint32_t>
parse_cpu_list(const std::string &text);
[[nodiscard]] std::string current_process_affinity_cpu_list();
void bind_process_to_cpus(const std::vector<std::uint32_t> &cpus);
struct ThreadRuntimeState final {
  bool bound;
  bool dynamic;
  int maximum_threads;
};
void require_thread_launch_environment(const ProbeSettings &settings);
void require_thread_runtime_binding(const ProbeSettings &settings,
                                    const ThreadRuntimeState &observed);
void configure_thread_runtime(const ProbeSettings &settings);
[[nodiscard]] CpuIdentity collect_cpu_identity(const ProbeSettings &settings);
[[nodiscard]] ExecutableIdentity
collect_executable_identity(const ProbeSettings &settings);
[[nodiscard]] ExecutionBinding
collect_execution_binding(const ProbeSettings &settings, const CpuIdentity &cpu,
                          ExecutableIdentity executable,
                          RuntimeIdentity runtime);
[[nodiscard]] MachineState
collect_machine_state(const std::vector<std::uint32_t> &cpus);
[[nodiscard]] std::string
measurement_binding_digest(const RoofProbeEvidence &evidence);

} // namespace kamerton::cpu_roof_probe
