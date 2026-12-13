#include "cpu_roof_probe/identity.hpp"
#include "source_identity.hpp"

#include <gnu/libc-version.h>
#include <omp.h>
#include <sched.h>
#include <sys/utsname.h>

#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/evidence_bundle.hpp"
#include "cpu_roof_probe/linux_text.hpp"
#include "cpu_roof_probe/sha256.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

constexpr std::string_view execution_binding_domain =
    "kamerton-linux-cpu-roof-execution-binding-v1";
constexpr std::string_view measurement_binding_domain =
    "kamerton-diagnostic-cpu-measurement-binding-v1";

using ::kamerton::cpu_roof_probe::read_linux_text;

[[nodiscard]] std::uint64_t
read_positive_frequency(const std::filesystem::path &path,
                        const std::string_view label) {
  const std::uint64_t value = parse_linux_unsigned({
      .text = read_linux_text(path),
      .label = label,
  });
  if (value == 0) {
    throw ProbeError("Linux CPU frequency identity must be positive: " +
                     std::string(label));
  }
  return value;
}

[[nodiscard]] std::string read_current_affinity_cpu_list() {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) {
    throw ProbeError("cannot read process CPU affinity");
  }
  std::vector<std::uint32_t> cpus;
  for (std::uint32_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &mask) != 0) {
      cpus.push_back(cpu);
    }
  }
  return format_cpu_list(cpus);
}

[[nodiscard]] std::string nul_digest(const std::vector<std::string> &fields) {
  std::string serialized;
  for (const std::string &field : fields) {
    if (field.contains('\0')) {
      throw ProbeError("CPU-roof binding field contains NUL");
    }
    serialized.append(field);
    serialized.push_back('\0');
  }
  return sha256_text(serialized);
}

void append_file_fields(std::vector<std::string> &fields,
                        const FileIdentity &file) {
  fields.push_back(file.origin_absolute_path.string());
  fields.push_back(file.evidence_repository_relative_path);
  fields.push_back(file.sha256);
  fields.push_back(std::to_string(file.byte_count));
}

void append_state_fields(std::vector<std::string> &fields,
                         const MachineState &state) {
  fields.push_back(state.process_affinity_cpu_list);
  fields.push_back(
      hardware_limits::round_trip_floating_text(state.load_average_1m));
  for (const CpuFrequencyState &frequency : state.frequencies) {
    fields.push_back(std::to_string(frequency.cpu));
    fields.push_back(frequency.governor);
    fields.push_back(frequency.energy_performance_preference);
    fields.push_back(std::to_string(frequency.scaling_min_frequency_khz));
    fields.push_back(std::to_string(frequency.scaling_max_frequency_khz));
    fields.push_back(std::to_string(frequency.scaling_current_frequency_khz));
  }
}

void append_fitness_sample_fields(std::vector<std::string> &fields,
                                  const FitnessSample &sample) {

  fields.push_back(std::to_string(sample.sample_index));
  fields.push_back(std::to_string(sample.elapsed_nanoseconds));
  fields.push_back(
      hardware_limits::round_trip_floating_text(sample.load_average_1m));
  fields.push_back(std::to_string(sample.cpu_temperature_millicelsius));
  fields.push_back(std::to_string(sample.memory_total_kibibytes));
  fields.push_back(std::to_string(sample.memory_available_kibibytes));
  fields.push_back(std::to_string(sample.swap_total_kibibytes));
  fields.push_back(std::to_string(sample.swap_free_kibibytes));
  for (const std::uint64_t counter : sample.cpu_stat_counters) {
    fields.push_back(std::to_string(counter));
  }
  fields.push_back(std::to_string(sample.swap_pages_in));
  fields.push_back(std::to_string(sample.swap_pages_out));
}

void append_fitness_fields(std::vector<std::string> &fields,
                           const FitnessEvidence &fitness) {
  fields.insert(
      fields.end(),
      {
          fitness.scope.cpu_usage_source,
          fitness.scope.cpu_usage_visibility,
          fitness.scope.load_source,
          fitness.scope.load_visibility,
          fitness.scope.memory_source,
          fitness.scope.swap_paging_source,
          fitness.scope.swap_paging_visibility,
          fitness.scope.temperature_source_absolute_path.string(),
          fitness.scope.process_visibility,
          fitness.scope.pid_namespace_identity,
          fitness.scope.publication_scope,
          std::to_string(fitness_preflight_sample_count),
          std::to_string(fitness_preflight_interval_nanoseconds),
          std::to_string(maximum_preflight_cpu_busy_percent),
          std::to_string(maximum_cpu_temperature_millicelsius),
          std::to_string(maximum_cpu_temperature_drift_millicelsius),
          std::to_string(minimum_available_memory_ratio_numerator),
          std::to_string(minimum_available_memory_ratio_denominator),
          "true",
          std::to_string(fitness.preflight_start_monotonic_nanoseconds),
      });
  for (const FitnessSample &sample : fitness.preflight_samples) {
    append_fitness_sample_fields(fields, sample);
  }
  append_fitness_sample_fields(fields, fitness.postflight_sample);
  fields.push_back(
      std::to_string(fitness.absolute_temperature_drift_millicelsius));
  fields.emplace_back(fitness.postflight_limits_passed ? "true" : "false");
}

[[nodiscard]] PlatformIdentity collect_platform_identity() {
  struct utsname kernel_identity{};
  if (::uname(&kernel_identity) != 0) {
    throw ProbeError("cannot read Linux platform identity");
  }
  return PlatformIdentity{
      .operating_system = "Linux",
      .kernel_release = std::span(kernel_identity.release).data(),
      .machine = std::span(kernel_identity.machine).data(),
      .libc_version = gnu_get_libc_version(),
      .byte_order =
          std::endian::native == std::endian::little ? "little" : "big",
  };
}

} // namespace

std::string current_process_affinity_cpu_list() {
  return read_current_affinity_cpu_list();
}

std::vector<std::uint32_t> parse_cpu_list(const std::string &text) {
  std::set<std::uint32_t> cpus;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t comma = text.find(',', start);
    const std::string token = text.substr(start, comma - start);
    const std::size_t dash = token.find('-');
    const std::uint64_t first = parse_linux_unsigned({
        .text = token.substr(0, dash),
        .label = "CPU list",
    });
    const std::uint64_t last = dash == std::string::npos
                                   ? first
                                   : parse_linux_unsigned({
                                         .text = token.substr(dash + 1),
                                         .label = "CPU list",
                                     });
    if (last < first || last >= CPU_SETSIZE) {
      throw ProbeError("CPU list contains an invalid or unsupported range");
    }
    for (std::uint64_t cpu = first; cpu <= last; ++cpu) {
      cpus.insert(static_cast<std::uint32_t>(cpu));
    }
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  if (cpus.empty()) {
    throw ProbeError("CPU list must not be empty");
  }
  return {cpus.begin(), cpus.end()};
}

void bind_process_to_cpus(const std::vector<std::uint32_t> &cpus) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (const std::uint32_t cpu : cpus) {
    CPU_SET(cpu, &mask);
  }
  if (::sched_setaffinity(0, sizeof(mask), &mask) != 0) {
    const std::error_code error(errno, std::generic_category());
    throw ProbeError("cannot bind CPU-roof process affinity: " +
                     error.message());
  }
  if (current_process_affinity_cpu_list() != format_cpu_list(cpus)) {
    throw ProbeError(
        "kernel did not retain the requested CPU-roof process affinity");
  }
}

void require_thread_launch_environment(const ProbeSettings &settings) {
  const std::string threads = std::to_string(settings.thread_count);
  std::ostringstream places;
  for (std::size_t index = 0; index < settings.selected_cpus.size(); ++index) {
    if (index > 0) {
      places << ',';
    }
    places << '{' << settings.selected_cpus[index] << '}';
  }
  const std::array<std::pair<const char *, std::string>, 4>
      expected_environment{
          {
              {"OMP_NUM_THREADS", threads},
              {"OMP_DYNAMIC", "false"},
              {"OMP_PROC_BIND", "true"},
              {"OMP_PLACES", places.str()},
          },
  };
  for (const auto &[name, expected] : expected_environment) {
    const char *observed = std::getenv(name);
    if (observed == nullptr || std::string_view(observed) != expected) {
      throw ProbeError(std::string("launch environment must bind ") + name +
                       "=" + expected);
    }
  }
}

void require_thread_runtime_binding(const ProbeSettings &settings,
                                    const ThreadRuntimeState &observed) {
  if (!observed.bound || observed.dynamic ||
      std::cmp_not_equal(observed.maximum_threads, settings.thread_count)) {
    throw ProbeError(
        "loaded OpenMP runtime did not retain explicit launch-time binding");
  }
}

void configure_thread_runtime(const ProbeSettings &settings) {
  require_thread_launch_environment(settings);
  require_thread_runtime_binding(
      settings, {
                    .bound = omp_get_proc_bind() == omp_proc_bind_true,
                    .dynamic = omp_get_dynamic() != 0,
                    .maximum_threads = omp_get_max_threads(),
                });
}

ExecutableIdentity collect_executable_identity(const ProbeSettings &settings) {
  const std::filesystem::path root =
      std::filesystem::canonical(settings.repository_root);
  const FileIdentity executable_source =
      file_identity(settings.executable_path);
  if (executable_source.origin_absolute_path !=
      std::filesystem::canonical("/proc/self/exe")) {
    throw ProbeError(
        "bound CPU-roof executable is not the currently executing binary");
  }
  const std::filesystem::path relative =
      std::filesystem::relative(executable_source.origin_absolute_path, root);
  if (!hardware_limits::is_repository_confined(relative)) {
    throw ProbeError(
        "CPU-roof executable must be a repository-confined regular file");
  }
  const FileIdentity executable_file =
      retain_file_in_evidence_store(settings, executable_source);
  return ExecutableIdentity{
      .executed_absolute_path = executable_file.origin_absolute_path,
      .executed_repository_relative_path = relative.generic_string(),
      .evidence_repository_relative_path =
          executable_file.evidence_repository_relative_path,
      .sha256 = executable_file.sha256,
      .byte_count = executable_file.byte_count,
  };
}

ExecutionBinding collect_execution_binding(const ProbeSettings &settings,
                                           const CpuIdentity &cpu,
                                           ExecutableIdentity executable,
                                           RuntimeIdentity runtime) {
  runtime.blas_library =
      retain_file_in_evidence_store(settings, runtime.blas_library);
  runtime.openmp_library =
      retain_file_in_evidence_store(settings, runtime.openmp_library);
  const PlatformIdentity platform = collect_platform_identity();
  const BuildIdentity build{
      .project_version = KAMERTON_PROJECT_VERSION,
      .build_type = KAMERTON_BUILD_TYPE,
      .compiler_id = KAMERTON_COMPILER_ID,
      .compiler_version = KAMERTON_COMPILER_VERSION,
      .cxx_standard = __cplusplus,
      .openmp_spec_date = _OPENMP,
  };
  std::vector<std::string> fields = {
      std::string(execution_binding_domain),
      executable.executed_repository_relative_path,
      executable.evidence_repository_relative_path,
      executable.sha256,
      std::to_string(executable.byte_count),
      platform.operating_system,
      platform.kernel_release,
      platform.machine,
      platform.libc_version,
      platform.byte_order,
      cpu.vendor_id,
      cpu.model_name,
      cpu.architecture,
      cpu.online_cpu_list,
      cpu.allowed_cpu_list,
      cpu.selected_cpu_list,
      std::to_string(cpu.selected_topology.size()),
      std::to_string(cpu.online_logical_cpu_count),
      std::to_string(cpu.selected_logical_cpu_count),
      std::to_string(cpu.selected_physical_core_count),
      std::to_string(cpu.selected_socket_count),
      cpu.numa_node_list,
      std::to_string(cpu.numa_node_count),
      std::to_string(cpu.aggregate_last_level_cache_bytes),
      cpu.isa_flags,
      cpu.isa_flags_sha256,
      build.project_version,
      build.build_type,
      build.compiler_id,
      build.compiler_version,
      std::to_string(build.cxx_standard),
      std::to_string(build.openmp_spec_date),
      runtime.blas_implementation,
      runtime.blas_config,
      runtime.blas_core_name,
      runtime.blas_parallel_kind,
      std::to_string(runtime.blas_thread_count),
      runtime.openmp_proc_bind,
  };
  for (const CpuTopologyEntry &entry : cpu.selected_topology) {
    fields.push_back(std::to_string(entry.cpu));
    fields.push_back(std::to_string(entry.core_id));
    fields.push_back(std::to_string(entry.package_id));
    fields.push_back(std::to_string(entry.numa_node_id));
  }
  append_file_fields(fields, runtime.blas_library);
  append_file_fields(fields, runtime.openmp_library);
  const std::string source(hardware_limits::configured_source_identity());
  fields.push_back(source);
  return ExecutionBinding{
      .executable = std::move(executable),
      .platform = platform,
      .cpu = cpu,
      .build = build,
      .runtime = std::move(runtime),
      .sha256 = nul_digest(fields),
      .source_json = source,
  };
}

MachineState collect_machine_state(const std::vector<std::uint32_t> &cpus) {
  std::array<double, 1> load{};
  if (::getloadavg(load.data(), static_cast<int>(load.size())) != 1) {
    throw ProbeError("cannot read one-minute load average");
  }
  if (!std::isfinite(load[0]) || load[0] < 0.0) {
    throw ProbeError(
        "Linux one-minute load average must be finite and nonnegative");
  }
  std::vector<CpuFrequencyState> frequencies;
  frequencies.reserve(cpus.size());
  for (const std::uint32_t cpu : cpus) {
    const std::filesystem::path root =
        std::filesystem::path("/sys/devices/system/cpu") /
        ("cpu" + std::to_string(cpu)) / "cpufreq";
    CpuFrequencyState frequency{
        .cpu = cpu,
        .governor = read_linux_text(root / "scaling_governor"),
        .energy_performance_preference =
            read_linux_text(root / "energy_performance_preference"),
        .scaling_min_frequency_khz = read_positive_frequency(
            root / "scaling_min_freq", "scaling minimum frequency"),
        .scaling_max_frequency_khz = read_positive_frequency(
            root / "scaling_max_freq", "scaling maximum frequency"),
        .scaling_current_frequency_khz = read_positive_frequency(
            root / "scaling_cur_freq", "scaling current frequency"),
    };
    if (frequency.scaling_min_frequency_khz >
        frequency.scaling_max_frequency_khz) {
      throw ProbeError("Linux CPU scaling minimum exceeds scaling maximum");
    }
    frequencies.push_back(std::move(frequency));
  }
  return MachineState{
      .process_affinity_cpu_list = current_process_affinity_cpu_list(),
      .load_average_1m = load[0],
      .frequencies = std::move(frequencies),
  };
}

std::string measurement_binding_digest(const RoofProbeEvidence &evidence) {
  std::vector<std::string> fields = {
      std::string(measurement_binding_domain),
      evidence.session_id,
      evidence.execution_binding.sha256,
      std::to_string(evidence.settings.thread_count),
      format_cpu_list(evidence.settings.selected_cpus),
      std::to_string(evidence.settings.matrix.rows),
      std::to_string(evidence.settings.matrix.columns),
      std::to_string(evidence.settings.matrix.contraction),
      std::to_string(evidence.settings.warmup_iterations),
      std::to_string(evidence.settings.compute_iterations_per_sample),
      std::to_string(evidence.settings.sample_count),
      std::to_string(evidence.settings.buffer_bytes),
      std::to_string(evidence.settings.warmup_iterations),
      std::to_string(evidence.settings.bandwidth_iterations_per_sample),
      std::to_string(evidence.settings.sample_count),
      evidence.settings.operand_format,
      "fp32",
      "fp32",
  };
  append_state_fields(fields, evidence.before);
  append_state_fields(fields, evidence.after);
  append_fitness_fields(fields, evidence.fitness);
  return nul_digest(fields);
}

} // namespace kamerton::cpu_roof_probe
