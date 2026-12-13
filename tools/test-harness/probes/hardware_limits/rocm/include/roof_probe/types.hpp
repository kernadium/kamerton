#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "common.hpp"

namespace kamerton::roof_probe {

using hardware_limits::maximum_sample_count;
using hardware_limits::minimum_sample_count;

using ::kamerton::hardware_limits::MatrixDimensions;

struct ProbeSettings final {
  std::uint32_t sample_count;
  std::uint32_t warmup_iterations;
  std::uint32_t compute_iterations_per_sample;
  std::uint32_t bandwidth_iterations_per_sample;
  MatrixDimensions compute_dimensions;
  std::uint64_t bandwidth_buffer_bytes;
  std::string operand_format = "fp32";
  std::string output_format = "fp32";
};

struct CommandLineOptions final {
  std::filesystem::path repository_root;
  std::filesystem::path evidence_root;
  std::filesystem::path report_path;
  std::string session_id;
  std::int32_t device_ordinal;
  ProbeSettings settings;
};

using ::kamerton::hardware_limits::ExecutableIdentity;

struct DeviceIdentity final {
  std::int32_t ordinal;
  std::string name;
  std::string architecture;
  std::string pci_bus_id;
  std::uint64_t total_global_memory_bytes;
  std::uint64_t l2_cache_bytes;
};

struct RuntimeLibraryIdentity final {
  std::filesystem::path loaded_absolute_path;
  std::string sha256;
  std::uint64_t byte_count;
};

struct RuntimeIdentity final {
  std::int32_t hip_runtime_version;
  std::int32_t hip_driver_version;
  std::string rocblas_version;
  std::string compiler_id;
  std::string compiler_version;
  std::string build_type;
  std::string kernel_release;
  std::string byte_order;
  RuntimeLibraryIdentity hip_library;
  RuntimeLibraryIdentity rocblas_library;
};

struct ExecutionBinding final {
  ExecutableIdentity executable;
  DeviceIdentity device;
  RuntimeIdentity runtime;
  std::string sha256;
  std::string source_json;
};

using ::kamerton::hardware_limits::RawSampleSeries;

struct CompleteOutputWitness final {
  std::uint32_t validated_sample_count;
  std::string expected_output_sha256;
  std::vector<std::string> observed_output_sha256;
};

using ComputeCorrectnessWitness = CompleteOutputWitness;
using BandwidthCorrectnessWitness = CompleteOutputWitness;

struct ComputeMeasurement final {
  RawSampleSeries samples;
  ComputeCorrectnessWitness witness;
};

struct BandwidthMeasurement final {
  RawSampleSeries samples;
  BandwidthCorrectnessWitness witness;
};

struct RoofProbeEvidence final {
  std::string session_id;
  ExecutionBinding execution_binding;
  std::string measurement_binding_sha256;
  MatrixDimensions compute_dimensions;
  std::uint64_t bandwidth_buffer_bytes;
  ComputeMeasurement compute;
  BandwidthMeasurement memory_bandwidth;
  std::string operand_format = "fp32";
  std::string output_format = "fp32";
};

} // namespace kamerton::roof_probe
