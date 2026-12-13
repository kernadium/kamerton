#pragma once

#include "common.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace kamerton::cpu_roof_probe {

using hardware_limits::maximum_sample_count;
using hardware_limits::minimum_sample_count;
// contract: inherited standalone diagnostic policy; standalone diagnostic
// cache/fitness admission constants. They are deliberately conservative
// diagnostics, not benchmark tolerances or manufacturer limits. The sample
// cadence is four observations over 30 seconds (three 10-second windows);
// memory reserves 20%, whole-host /proc/stat CPU busy <=5% (excluding idle
// and iowait, including steal; load average is recorded as diagnostic only),
// whole-host /proc/vmstat swap paging counters (pswpin, pswpout) stay
// unchanged across preflight and postflight (swap total/free is recorded as
// diagnostic observation only), temperature <=80 C and drift <=5 C.
// Changing these changes diagnostic acquisition admission/fitness or the cache
// regime; it does not change benchmark work, hardware capacity or tolerances.
inline constexpr std::uint64_t minimum_dram_working_set_to_llc_ratio = 4;
inline constexpr std::uint32_t fitness_preflight_sample_count = 4;
inline constexpr std::uint64_t fitness_preflight_interval_nanoseconds =
    10'000'000'000U;
inline constexpr std::uint64_t maximum_preflight_cpu_busy_percent = 5;
inline constexpr std::size_t proc_stat_cpu_counter_count = 8;
inline constexpr std::uint64_t maximum_cpu_temperature_millicelsius = 80'000;
inline constexpr std::uint64_t maximum_cpu_temperature_drift_millicelsius =
    5'000;
inline constexpr std::uint64_t minimum_available_memory_ratio_numerator = 4;
inline constexpr std::uint64_t minimum_available_memory_ratio_denominator = 5;

using hardware_limits::MatrixDimensions;

struct ProbeSettings final {
  std::string session_id;
  std::filesystem::path repository_root;
  std::filesystem::path executable_path;
  std::filesystem::path report_path;
  std::filesystem::path evidence_root;
  std::filesystem::path blas_library_path;
  std::filesystem::path temperature_sensor_path;
  std::vector<std::uint32_t> selected_cpus;
  std::uint32_t thread_count;
  std::uint32_t warmup_iterations;
  std::uint32_t sample_count;
  std::uint32_t compute_iterations_per_sample;
  std::uint32_t bandwidth_iterations_per_sample;
  MatrixDimensions matrix;
  std::uint64_t buffer_bytes;
  std::string operand_format = "fp32";
};

struct FileIdentity final {
  std::filesystem::path origin_absolute_path;
  std::string evidence_repository_relative_path;
  std::string sha256;
  std::uint64_t byte_count;
};

using hardware_limits::ExecutableIdentity;

struct PlatformIdentity final {
  std::string operating_system;
  std::string kernel_release;
  std::string machine;
  std::string libc_version;
  std::string byte_order;
};

struct CpuTopologyEntry final {
  std::uint32_t cpu;
  std::uint32_t core_id;
  std::uint32_t package_id;
  std::uint32_t numa_node_id;
};

struct CpuIdentity final {
  std::string vendor_id;
  std::string model_name;
  std::string architecture;
  std::string online_cpu_list;
  std::string allowed_cpu_list;
  std::string selected_cpu_list;
  std::vector<CpuTopologyEntry> selected_topology;
  std::uint32_t online_logical_cpu_count;
  std::uint32_t selected_logical_cpu_count;
  std::uint32_t selected_physical_core_count;
  std::uint32_t selected_socket_count;
  std::string numa_node_list;
  std::uint32_t numa_node_count;
  std::uint64_t aggregate_last_level_cache_bytes;
  std::string isa_flags;
  std::string isa_flags_sha256;
};

struct BuildIdentity final {
  std::string project_version;
  std::string build_type;
  std::string compiler_id;
  std::string compiler_version;
  std::uint64_t cxx_standard;
  std::uint64_t openmp_spec_date;
};

struct RuntimeIdentity final {
  std::string blas_implementation;
  std::string blas_config;
  std::string blas_core_name;
  std::string blas_parallel_kind;
  std::uint32_t blas_thread_count;
  std::string openmp_proc_bind;
  FileIdentity blas_library;
  FileIdentity openmp_library;
};

struct ExecutionBinding final {
  ExecutableIdentity executable;
  PlatformIdentity platform;
  CpuIdentity cpu;
  BuildIdentity build;
  RuntimeIdentity runtime;
  std::string sha256;
  std::string source_json;
};

struct CpuFrequencyState final {
  std::uint32_t cpu;
  std::string governor;
  std::string energy_performance_preference;
  std::uint64_t scaling_min_frequency_khz;
  std::uint64_t scaling_max_frequency_khz;
  std::uint64_t scaling_current_frequency_khz;
};

struct MachineState final {
  std::string process_affinity_cpu_list;
  double load_average_1m;
  std::vector<CpuFrequencyState> frequencies;
};

struct FitnessScope final {
  std::string cpu_usage_source;
  std::string cpu_usage_visibility;
  std::string load_source;
  std::string load_visibility;
  std::string memory_source;
  std::string swap_paging_source;
  std::string swap_paging_visibility;
  std::filesystem::path temperature_source_absolute_path;
  std::string process_visibility;
  std::string pid_namespace_identity;
  std::string publication_scope;
};

struct FitnessSample final {
  std::uint32_t sample_index;
  std::uint64_t elapsed_nanoseconds;
  double load_average_1m;
  std::uint64_t cpu_temperature_millicelsius;
  std::uint64_t memory_total_kibibytes;
  std::uint64_t memory_available_kibibytes;
  std::uint64_t swap_total_kibibytes;
  std::uint64_t swap_free_kibibytes;
  std::array<std::uint64_t, proc_stat_cpu_counter_count> cpu_stat_counters{};
  std::uint64_t swap_pages_in{};
  std::uint64_t swap_pages_out{};
};

struct FitnessEvidence final {
  FitnessScope scope;
  std::uint64_t preflight_start_monotonic_nanoseconds;
  std::vector<FitnessSample> preflight_samples;
  FitnessSample postflight_sample;
  std::uint64_t absolute_temperature_drift_millicelsius;
  bool postflight_limits_passed;
};

using hardware_limits::RawSampleSeries;

struct ComputeWitness final {
  std::string poison_bit_pattern;
  std::uint64_t output_element_index;
  float expected_value;
  std::vector<float> observed_values;
  std::string expected_output_sha256;
  std::vector<std::string> observed_output_sha256;
};

struct ComputeMeasurement final {
  RawSampleSeries samples;
  ComputeWitness witness;
};

struct BandwidthWitness final {
  std::vector<std::uint64_t> poison_offsets;
  std::vector<std::uint8_t> poison_bytes;
  std::vector<std::uint8_t> expected_boundary_bytes;
  std::vector<std::vector<std::uint8_t>> observed_boundary_bytes;
  std::string source_sha256;
  std::vector<std::string> observed_destination_sha256;
};

struct BandwidthMeasurement final {
  RawSampleSeries samples;
  BandwidthWitness witness;
};

struct RoofProbeEvidence final {
  std::string session_id;
  ExecutionBinding execution_binding;
  std::string measurement_binding_sha256;
  MachineState before;
  MachineState after;
  FitnessEvidence fitness;
  ProbeSettings settings;
  ComputeMeasurement compute;
  BandwidthMeasurement bandwidth;
};

} // namespace kamerton::cpu_roof_probe
