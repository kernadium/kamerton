#include "cpu_roof_probe/report.hpp"

#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "cpu_roof_probe/atomic_file.hpp"
#include "cpu_roof_probe/json.hpp"
#include "cpu_roof_probe/measurements.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

void render_file_identity(std::ostringstream &output,
                          const FileIdentity &file) {
  output << "{\"loaded_absolute_path\":"
         << json_string(file.origin_absolute_path.string())
         << ",\"evidence_repository_relative_path\":"
         << json_string(file.evidence_repository_relative_path)
         << ",\"sha256\":" << json_string(file.sha256)
         << ",\"byte_count\":" << json_string(std::to_string(file.byte_count))
         << '}';
}

void render_cpu_identity(std::ostringstream &output, const CpuIdentity &cpu) {
  output << "{\"vendor_id\":" << json_string(cpu.vendor_id)
         << ",\"model_name\":" << json_string(cpu.model_name)
         << ",\"architecture\":" << json_string(cpu.architecture)
         << ",\"online_cpu_list\":" << json_string(cpu.online_cpu_list)
         << ",\"allowed_cpu_list\":" << json_string(cpu.allowed_cpu_list)
         << ",\"selected_cpu_list\":" << json_string(cpu.selected_cpu_list)
         << ",\"selected_topology\":[";
  for (std::size_t index = 0; index < cpu.selected_topology.size(); ++index) {
    if (index > 0) {
      output << ',';
    }
    const CpuTopologyEntry &entry = cpu.selected_topology[index];
    output << "{\"cpu\":" << entry.cpu << ",\"core_id\":" << entry.core_id
           << ",\"package_id\":" << entry.package_id
           << ",\"numa_node_id\":" << entry.numa_node_id << '}';
  }
  output << "]"
         << ",\"online_logical_cpu_count\":"
         << json_string(std::to_string(cpu.online_logical_cpu_count))
         << ",\"selected_logical_cpu_count\":"
         << json_string(std::to_string(cpu.selected_logical_cpu_count))
         << ",\"selected_physical_core_count\":"
         << json_string(std::to_string(cpu.selected_physical_core_count))
         << ",\"selected_socket_count\":"
         << json_string(std::to_string(cpu.selected_socket_count))
         << ",\"numa_node_list\":" << json_string(cpu.numa_node_list)
         << ",\"numa_node_count\":"
         << json_string(std::to_string(cpu.numa_node_count))
         << ",\"aggregate_last_level_cache_bytes\":"
         << json_string(std::to_string(cpu.aggregate_last_level_cache_bytes))
         << ",\"isa_flags\":" << json_string(cpu.isa_flags)
         << ",\"isa_flags_sha256\":" << json_string(cpu.isa_flags_sha256)
         << '}';
}

void render_execution_binding(std::ostringstream &output,
                              const ExecutionBinding &binding) {
  output << "{\"algorithm\":\"sha256-nul-delimited-v1\",\"sha256\":"
         << json_string(binding.sha256)
         << ",\"executable\":{\"executed_repository_relative_path\":"
         << json_string(binding.executable.executed_repository_relative_path)
         << ",\"evidence_repository_relative_path\":"
         << json_string(binding.executable.evidence_repository_relative_path)
         << ",\"sha256\":" << json_string(binding.executable.sha256)
         << ",\"byte_count\":"
         << json_string(std::to_string(binding.executable.byte_count))
         << "},\"platform\":{"
         << "\"operating_system\":"
         << json_string(binding.platform.operating_system)
         << ",\"kernel_release\":"
         << json_string(binding.platform.kernel_release)
         << ",\"machine\":" << json_string(binding.platform.machine)
         << ",\"libc_version\":" << json_string(binding.platform.libc_version)
         << ",\"byte_order\":" << json_string(binding.platform.byte_order)
         << "},\"cpu\":";
  render_cpu_identity(output, binding.cpu);
  output << ",\"build\":{\"project_version\":"
         << json_string(binding.build.project_version)
         << ",\"build_type\":" << json_string(binding.build.build_type)
         << ",\"compiler_id\":" << json_string(binding.build.compiler_id)
         << ",\"compiler_version\":"
         << json_string(binding.build.compiler_version) << ",\"cxx_standard\":"
         << json_string(std::to_string(binding.build.cxx_standard))
         << ",\"openmp_spec_date\":"
         << json_string(std::to_string(binding.build.openmp_spec_date))
         << "},\"runtime\":{\"blas_implementation\":"
         << json_string(binding.runtime.blas_implementation)
         << ",\"blas_config\":" << json_string(binding.runtime.blas_config)
         << ",\"blas_core_name\":"
         << json_string(binding.runtime.blas_core_name)
         << ",\"blas_parallel_kind\":"
         << json_string(binding.runtime.blas_parallel_kind)
         << ",\"blas_thread_count\":" << binding.runtime.blas_thread_count
         << ",\"openmp_proc_bind\":"
         << json_string(binding.runtime.openmp_proc_bind)
         << ",\"blas_library\":";
  render_file_identity(output, binding.runtime.blas_library);
  output << ",\"openmp_library\":";
  render_file_identity(output, binding.runtime.openmp_library);
  output << "},\"source\":" << binding.source_json << "}";
}

void render_machine_state(std::ostringstream &output,
                          const MachineState &state) {
  output << "{\"process_affinity_cpu_list\":"
         << json_string(state.process_affinity_cpu_list)
         << ",\"load_average_1m\":" << std::setprecision(17)
         << state.load_average_1m << ",\"frequencies\":[";
  for (std::size_t index = 0; index < state.frequencies.size(); ++index) {
    if (index > 0) {
      output << ',';
    }
    const CpuFrequencyState &frequency = state.frequencies[index];
    output << "{\"cpu\":" << frequency.cpu
           << ",\"governor\":" << json_string(frequency.governor)
           << ",\"energy_performance_preference\":"
           << json_string(frequency.energy_performance_preference)
           << ",\"scaling_min_frequency_khz\":"
           << json_string(std::to_string(frequency.scaling_min_frequency_khz))
           << ",\"scaling_max_frequency_khz\":"
           << json_string(std::to_string(frequency.scaling_max_frequency_khz))
           << ",\"scaling_current_frequency_khz\":"
           << json_string(
                  std::to_string(frequency.scaling_current_frequency_khz))
           << '}';
  }
  output << "]}";
}

void render_fitness_sample(std::ostringstream &output,
                           const FitnessSample &sample) {
  output << "{\"sample_index\":" << sample.sample_index
         << ",\"elapsed_nanoseconds\":"
         << json_string(std::to_string(sample.elapsed_nanoseconds))
         << ",\"load_average_1m\":" << std::setprecision(17)
         << sample.load_average_1m << ",\"cpu_temperature_millicelsius\":"
         << json_string(std::to_string(sample.cpu_temperature_millicelsius))
         << ",\"memory_total_kibibytes\":"
         << json_string(std::to_string(sample.memory_total_kibibytes))
         << ",\"memory_available_kibibytes\":"
         << json_string(std::to_string(sample.memory_available_kibibytes))
         << ",\"swap_total_kibibytes\":"
         << json_string(std::to_string(sample.swap_total_kibibytes))
         << ",\"swap_free_kibibytes\":"
         << json_string(std::to_string(sample.swap_free_kibibytes))
         << ",\"cpu_stat_counters\":[";
  for (std::size_t index = 0; index < sample.cpu_stat_counters.size();
       ++index) {
    if (index > 0) {
      output << ',';
    }
    output << json_string(std::to_string(sample.cpu_stat_counters[index]));
  }
  output << "],\"swap_pages_in\":"
         << json_string(std::to_string(sample.swap_pages_in))
         << ",\"swap_pages_out\":"
         << json_string(std::to_string(sample.swap_pages_out)) << '}';
}

void render_fitness(std::ostringstream &output,
                    const FitnessEvidence &fitness) {
  output
      << "{\"policy_id\":\"cpu-sustained-quiet-v3\",\"scope\":{"
      << "\"cpu_usage_source\":" << json_string(fitness.scope.cpu_usage_source)
      << ",\"cpu_usage_visibility\":"
      << json_string(fitness.scope.cpu_usage_visibility)
      << ",\"load_source\":" << json_string(fitness.scope.load_source)
      << ",\"load_visibility\":" << json_string(fitness.scope.load_visibility)
      << ",\"memory_source\":" << json_string(fitness.scope.memory_source)
      << ",\"swap_paging_source\":"
      << json_string(fitness.scope.swap_paging_source)
      << ",\"swap_paging_visibility\":"
      << json_string(fitness.scope.swap_paging_visibility)
      << ",\"temperature_source_absolute_path\":"
      << json_string(fitness.scope.temperature_source_absolute_path.string())
      << ",\"process_visibility\":"
      << json_string(fitness.scope.process_visibility)
      << ",\"pid_namespace_identity\":"
      << json_string(fitness.scope.pid_namespace_identity)
      << ",\"publication_scope\":"
      << json_string(fitness.scope.publication_scope)
      << "},\"thresholds\":{\"preflight_sample_count\":"
      << fitness_preflight_sample_count
      << ",\"preflight_interval_nanoseconds\":"
      << json_string(std::to_string(fitness_preflight_interval_nanoseconds))
      << ",\"maximum_cpu_busy_percent\":" << maximum_preflight_cpu_busy_percent
      << ",\"maximum_cpu_temperature_millicelsius\":"
      << json_string(std::to_string(maximum_cpu_temperature_millicelsius))
      << ",\"maximum_cpu_temperature_drift_millicelsius\":"
      << json_string(std::to_string(maximum_cpu_temperature_drift_millicelsius))
      << ",\"minimum_available_memory_ratio_numerator\":"
      << json_string(std::to_string(minimum_available_memory_ratio_numerator))
      << ",\"minimum_available_memory_ratio_denominator\":"
      << json_string(std::to_string(minimum_available_memory_ratio_denominator))
      << ",\"require_no_swap_paging\":true},\"preflight\":{\"verdict\":"
         "\"pass\","
      << "\"start_monotonic_nanoseconds\":"
      << json_string(
             std::to_string(fitness.preflight_start_monotonic_nanoseconds))
      << ",\"samples\":[";
  for (std::size_t index = 0; index < fitness.preflight_samples.size();
       ++index) {
    if (index > 0) {
      output << ',';
    }
    render_fitness_sample(output, fitness.preflight_samples[index]);
  }
  output << "]},\"postflight\":{\"sample\":";
  render_fitness_sample(output, fitness.postflight_sample);
  output << ",\"absolute_temperature_drift_millicelsius\":"
         << json_string(
                std::to_string(fitness.absolute_temperature_drift_millicelsius))
         << ",\"limits_passed\":"
         << (fitness.postflight_limits_passed ? "true" : "false") << "}}";
}

using ::kamerton::hardware_limits::positive_floating_text;
using ::kamerton::hardware_limits::render_json_array;
using ::kamerton::hardware_limits::render_positive_floating_array;
using ::kamerton::hardware_limits::render_string_array;
using ::kamerton::hardware_limits::render_unsigned_64_string_array;

template <typename Value>
void render_number_array(std::ostringstream &output,
                         const std::vector<Value> &values) {
  render_json_array(output, values, [&](const Value &value) {
    output << std::setprecision(17) << +value;
  });
}

void render_nested_byte_array(
    std::ostringstream &output,
    const std::vector<std::vector<std::uint8_t>> &values) {
  render_json_array(output, values, [&](const std::vector<std::uint8_t> &row) {
    render_number_array(output, row);
  });
}

void render_raw_samples(std::ostringstream &output,
                        const RawSampleSeries &samples) {
  output << "{\"warmup_iterations\":" << samples.warmup_iterations
         << ",\"iterations_per_sample\":" << samples.iterations_per_sample
         << ",\"sample_durations_nanoseconds\":";
  render_unsigned_64_string_array(output, samples.durations_nanoseconds);
  output << ",\"samples_per_second\":";
  render_positive_floating_array(output, samples.rates_per_second);
  output << ",\"median_per_second\":"
         << positive_floating_text(samples.median_per_second) << '}';
}

void render_compute(std::ostringstream &output,
                    const RoofProbeEvidence &evidence) {
  const ComputeMeasurement &compute = evidence.compute;
  output
      << "{\"probe_id\":\"cpu-openblas-gemm-v2\","
      << "\"kind\":\"synchronized_cblas_gemm\",\"execution_binding_sha256\":"
      << json_string(evidence.execution_binding.sha256)
      << ",\"measurement_binding_sha256\":"
      << json_string(evidence.measurement_binding_sha256)
      << ",\"synchronization\":\"blocking_cpu_call_with_monotonic_raw_clock\","
      << "\"datatype\":" << json_string(evidence.settings.operand_format)
      << ",\"accumulation_datatype\":\"fp32\",\"output_datatype\":\"fp32\","
      << "\"matrix_order\":\"row_major\","
      << "\"transpose_left\":false,\"transpose_right\":false,\"alpha\":1,"
         "\"beta\":0,"
      << "\"thread_count\":" << evidence.settings.thread_count
      << ",\"dimensions\":{"
      << "\"rows\":"
      << json_string(std::to_string(evidence.settings.matrix.rows))
      << ",\"columns\":"
      << json_string(std::to_string(evidence.settings.matrix.columns))
      << ",\"contraction\":"
      << json_string(std::to_string(evidence.settings.matrix.contraction))
      << "},\"operations_per_iteration\":"
      << json_string(std::to_string(compute.samples.work_per_iteration))
      << ",\"correctness_witness\":{"
      << "\"kind\":\"poisoned_full_output_sha256\",\"poison_bit_pattern\":"
      << json_string(compute.witness.poison_bit_pattern)
      << ",\"output_element_index\":"
      << json_string(std::to_string(compute.witness.output_element_index))
      << ",\"expected_value\":" << std::setprecision(9)
      << compute.witness.expected_value << ",\"observed_values\":";
  render_number_array(output, compute.witness.observed_values);
  output << ",\"expected_output_sha256\":"
         << json_string(compute.witness.expected_output_sha256)
         << ",\"observed_output_sha256\":";
  render_string_array(output, compute.witness.observed_output_sha256);
  output << ",\"validated_sample_count\":"
         << compute.samples.durations_nanoseconds.size()
         << "},\"raw_samples\":";
  render_raw_samples(output, compute.samples);
  output << '}';
}

void render_bandwidth(std::ostringstream &output,
                      const RoofProbeEvidence &evidence) {
  const BandwidthMeasurement &bandwidth = evidence.bandwidth;
  const std::uint64_t working_set =
      checked_product({2, evidence.settings.buffer_bytes});
  output
      << "{\"probe_id\":\"cpu-openmp-disjoint-copy-dram-v1\","
      << "\"kind\":\"synchronized_parallel_disjoint_copy\","
      << "\"execution_binding_sha256\":"
      << json_string(evidence.execution_binding.sha256)
      << ",\"measurement_binding_sha256\":"
      << json_string(evidence.measurement_binding_sha256)
      << ",\"synchronization\":\"blocking_openmp_team_with_monotonic_raw_"
         "clock\","
      << "\"memory_scope\":\"dram_working_set_exceeds_aggregate_last_level_"
         "cache\","
      << "\"traffic_convention\":\"semantic_source_read_plus_destination_"
         "write\","
      << "\"thread_count\":" << evidence.settings.thread_count
      << ",\"source_and_destination_disjoint\":true,\"buffer_bytes\":"
      << json_string(std::to_string(evidence.settings.buffer_bytes))
      << ",\"working_set_bytes\":" << json_string(std::to_string(working_set))
      << ",\"aggregate_last_level_cache_bytes\":"
      << json_string(std::to_string(
             evidence.execution_binding.cpu.aggregate_last_level_cache_bytes))
      << ",\"minimum_working_set_to_llc_ratio\":"
      << json_string(std::to_string(minimum_dram_working_set_to_llc_ratio))
      << ",\"read_bytes_per_iteration\":"
      << json_string(std::to_string(evidence.settings.buffer_bytes))
      << ",\"written_bytes_per_iteration\":"
      << json_string(std::to_string(evidence.settings.buffer_bytes))
      << ",\"transferred_bytes_per_iteration\":"
      << json_string(std::to_string(bandwidth.samples.work_per_iteration))
      << ",\"correctness_witness\":{"
      << "\"kind\":\"poisoned_destination_full_sha256\",\"poison_offsets\":";
  render_unsigned_64_string_array(output, bandwidth.witness.poison_offsets);
  output << ",\"poison_bytes\":";
  render_number_array(output, bandwidth.witness.poison_bytes);
  output << ",\"expected_boundary_bytes\":";
  render_number_array(output, bandwidth.witness.expected_boundary_bytes);
  output << ",\"observed_boundary_bytes\":";
  render_nested_byte_array(output, bandwidth.witness.observed_boundary_bytes);
  output << ",\"source_sha256\":"
         << json_string(bandwidth.witness.source_sha256)
         << ",\"observed_destination_sha256\":";
  render_string_array(output, bandwidth.witness.observed_destination_sha256);
  output << ",\"validated_sample_count\":"
         << bandwidth.samples.durations_nanoseconds.size()
         << "},\"raw_samples\":";
  render_raw_samples(output, bandwidth.samples);
  output << '}';
}

} // namespace

std::string render_report(const RoofProbeEvidence &evidence) {
  std::ostringstream output;
  output << "{\"schema_version\":\"2.0\",\"policy_id\":\"diagnostic_cpu_roofs_"
            "v1\","
         << "\"evidence_kind\":\"executed_probe\",\"session_id\":"
         << json_string(evidence.session_id) << ",\"execution_binding\":";
  render_execution_binding(output, evidence.execution_binding);
  output
      << ",\"measurement_binding\":{\"algorithm\":\"sha256-nul-delimited-v1\","
      << "\"sha256\":" << json_string(evidence.measurement_binding_sha256)
      << "},\"machine_state\":{\"before\":";
  render_machine_state(output, evidence.before);
  output << ",\"after\":";
  render_machine_state(output, evidence.after);
  output << "},\"fitness\":";
  render_fitness(output, evidence.fitness);
  output << ",\"compute\":";
  render_compute(output, evidence);
  output << ",\"memory_bandwidth\":";
  render_bandwidth(output, evidence);
  output << "}\n";
  return output.str();
}

void write_report_atomically(const std::filesystem::path &path,
                             const RoofProbeEvidence &evidence) {
  publish_new_file_atomically(path, render_report(evidence));
}

} // namespace kamerton::cpu_roof_probe
