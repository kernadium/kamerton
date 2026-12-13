#include "roof_probe/report_writer.hpp"

#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common.hpp"
#include "roof_probe/atomic_file.hpp"
#include "roof_probe/errors.hpp"

namespace kamerton::roof_probe {
namespace {

using ::kamerton::hardware_limits::json_string;

[[nodiscard]] std::string string_array(const std::vector<std::string> &values) {
  std::ostringstream output;
  hardware_limits::render_string_array(output, values);
  return output.str();
}

// Values are already JSON encoded; labels are escaped here exactly once.
[[nodiscard]] std::string render_identity_fields(
    const std::vector<std::pair<std::string_view, std::string>> &fields) {
  std::ostringstream output;
  for (std::size_t index = 0; index < fields.size(); ++index) {
    output << "      " << json_string(fields[index].first) << ": "
           << fields[index].second
           << (index + 1 == fields.size() ? "\n" : ",\n");
  }
  return output.str();
}

[[nodiscard]] std::string
render_executable(const ExecutableIdentity &executable) {
  return render_identity_fields({
      {
          "executed_repository_relative_path",
          json_string(executable.executed_repository_relative_path),
      },
      {
          "evidence_repository_relative_path",
          json_string(executable.evidence_repository_relative_path),
      },
      {"sha256", json_string(executable.sha256)},
      {"byte_count", json_string(std::to_string(executable.byte_count))},
  });
}

[[nodiscard]] std::string render_device(const DeviceIdentity &device) {
  return render_identity_fields({
      {"ordinal", std::to_string(device.ordinal)},
      {"name", json_string(device.name)},
      {"architecture", json_string(device.architecture)},
      {"pci_bus_id", json_string(device.pci_bus_id)},
      {"l2_cache_bytes", json_string(std::to_string(device.l2_cache_bytes))},
      {
          "total_global_memory_bytes",
          json_string(std::to_string(device.total_global_memory_bytes)),
      },
  });
}

[[nodiscard]] std::string render_runtime(const RuntimeIdentity &runtime) {
  std::ostringstream output;
  output << "      \"hip_runtime_version\": "
         << json_string(std::to_string(runtime.hip_runtime_version)) << ",\n"
         << "      \"hip_driver_version\": "
         << json_string(std::to_string(runtime.hip_driver_version)) << ",\n"
         << "      \"rocblas_version\": "
         << json_string(runtime.rocblas_version) << ",\n"
         << "      \"compiler_id\": " << json_string(runtime.compiler_id)
         << ",\n"
         << "      \"compiler_version\": "
         << json_string(runtime.compiler_version) << ",\n"
         << "      \"build_type\": " << json_string(runtime.build_type) << ",\n"
         << "      \"kernel_release\": " << json_string(runtime.kernel_release)
         << ",\n"
         << "      \"byte_order\": " << json_string(runtime.byte_order)
         << ",\n";
  const std::pair<std::string_view, RuntimeLibraryIdentity> libraries[] = {
      {"hip_library", runtime.hip_library},
      {"rocblas_library", runtime.rocblas_library},
  };
  for (std::size_t index = 0; index < 2; ++index) {
    const auto &[name, library] = libraries[index];
    output << "      " << json_string(name) << ": {"
           << "\"loaded_absolute_path\": "
           << json_string(library.loaded_absolute_path.string())
           << ", \"sha256\": " << json_string(library.sha256)
           << ", \"byte_count\": "
           << json_string(std::to_string(library.byte_count)) << "}"
           << (index == 0 ? ",\n" : "\n");
  }
  return output.str();
}

[[nodiscard]] std::string render_binding(const ExecutionBinding &binding) {
  std::ostringstream output;
  output << "  \"execution_binding\": {\n"
         << "    \"algorithm\": \"sha256-nul-delimited-v1\",\n"
         << "    \"sha256\": " << json_string(binding.sha256) << ",\n"
         << "    \"executable\": {\n"
         << render_executable(binding.executable) << "    },\n"
         << "    \"device\": {\n"
         << render_device(binding.device) << "    },\n"
         << "    \"runtime\": {\n"
         << render_runtime(binding.runtime) << "    },\n"
         << "    \"source\": " << binding.source_json << "\n"
         << "  },\n";
  return output.str();
}

[[nodiscard]] std::string
render_measurement_binding(const RoofProbeEvidence &evidence) {
  std::ostringstream output;
  output << "  \"measurement_binding\": {\n"
         << "    \"algorithm\": \"sha256-nul-delimited-v1\",\n"
         << "    \"sha256\": "
         << json_string(evidence.measurement_binding_sha256) << "\n"
         << "  },\n";
  return output.str();
}

[[nodiscard]] std::string
render_raw_samples(const RawSampleSeries &samples,
                   const std::string_view indentation) {
  std::ostringstream output;
  output << indentation
         << "\"warmup_iterations\": " << samples.warmup_iterations << ",\n"
         << indentation
         << "\"iterations_per_sample\": " << samples.iterations_per_sample
         << ",\n"
         << indentation << "\"sample_durations_nanoseconds\": ";
  hardware_limits::render_unsigned_64_string_array(
      output, samples.durations_nanoseconds);
  output << ",\n" << indentation << "\"samples_per_second\": ";
  hardware_limits::render_positive_floating_array(output,
                                                  samples.rates_per_second);
  output << ",\n"
         << indentation << "\"median_per_second\": "
         << hardware_limits::positive_floating_text(samples.median_per_second)
         << '\n';
  return output.str();
}

[[nodiscard]] std::string
render_complete_witness(const CompleteOutputWitness &witness,
                        const std::string_view kind,
                        const std::string_view poison_field) {
  std::ostringstream output;
  output << "    \"correctness_witness\": {\n"
         << "      \"kind\": " << json_string(kind) << ",\n"
         << "      " << json_string(poison_field) << ": true,\n"
         << "      \"expected_output_sha256\": "
         << json_string(witness.expected_output_sha256) << ",\n"
         << "      \"observed_output_sha256\": "
         << string_array(witness.observed_output_sha256) << ",\n"
         << "      \"validated_sample_count\": "
         << witness.validated_sample_count << "\n    },\n";
  return output.str();
}

[[nodiscard]] std::string render_compute(const RoofProbeEvidence &evidence) {
  const MatrixDimensions &dimensions = evidence.compute_dimensions;
  std::ostringstream output;
  output << "  \"compute\": {\n"
         << "    \"probe_id\": \"rocm-rocblas-gemm-v2\",\n"
         << "    \"kind\": \"synchronized_rocblas_gemm\",\n"
         << "    \"execution_binding_sha256\": "
         << json_string(evidence.execution_binding.sha256) << ",\n"
         << "    \"measurement_binding_sha256\": "
         << json_string(evidence.measurement_binding_sha256) << ",\n"
         << "    \"synchronization\": "
            "\"host_monotonic_raw_clock_with_stream_sync\",\n"
         << "    \"datatype\": " << json_string(evidence.operand_format)
         << ",\n"
         << "    \"accumulation_datatype\": \"fp32\",\n"
         << "    \"output_datatype\": " << json_string(evidence.output_format)
         << ",\n"
         << "    \"matrix_order\": \"column_major\",\n"
         << "    \"transpose_left\": false,\n"
         << "    \"transpose_right\": false,\n"
         << "    \"alpha\": 1,\n"
         << "    \"beta\": 0,\n"
         << "    \"dimensions\": {\"rows\": "
         << json_string(std::to_string(dimensions.rows))
         << ", \"columns\": " << json_string(std::to_string(dimensions.columns))
         << ", \"contraction\": "
         << json_string(std::to_string(dimensions.contraction)) << "},\n"
         << "    \"operations_per_iteration\": "
         << json_string(
                std::to_string(evidence.compute.samples.work_per_iteration))
         << ",\n"
         << render_complete_witness(evidence.compute.witness,
                                    "complete_dense_ones_output_sha256",
                                    "poison_all_output_elements")
         << "    \"raw_samples\": {\n"
         << render_raw_samples(evidence.compute.samples, "      ") << "    }\n"
         << "  },\n";
  return output.str();
}

[[nodiscard]] std::string render_bandwidth(const RoofProbeEvidence &evidence) {
  const std::uint64_t buffer_bytes = evidence.bandwidth_buffer_bytes;
  std::ostringstream output;
  output << "  \"memory_bandwidth\": {\n"
         << "    \"probe_id\": \"rocm-device-copy-bandwidth-v1\",\n"
         << "    \"kind\": \"synchronized_device_to_device_copy\",\n"
         << "    \"execution_binding_sha256\": "
         << json_string(evidence.execution_binding.sha256) << ",\n"
         << "    \"measurement_binding_sha256\": "
         << json_string(evidence.measurement_binding_sha256) << ",\n"
         << "    \"synchronization\": "
            "\"host_monotonic_raw_clock_with_stream_sync\",\n"
         << "    \"copy_direction\": \"same_device_device_to_device\",\n"
         << "    \"source_and_destination_disjoint\": true,\n"
         << "    \"buffer_bytes\": "
         << json_string(std::to_string(buffer_bytes)) << ",\n"
         << "    \"read_bytes_per_iteration\": "
         << json_string(std::to_string(buffer_bytes)) << ",\n"
         << "    \"written_bytes_per_iteration\": "
         << json_string(std::to_string(buffer_bytes)) << ",\n"
         << "    \"transferred_bytes_per_iteration\": "
         << json_string(std::to_string(
                evidence.memory_bandwidth.samples.work_per_iteration))
         << ",\n"
         << render_complete_witness(evidence.memory_bandwidth.witness,
                                    "complete_copy_sha256",
                                    "poison_all_destination_bytes")
         << "    \"raw_samples\": {\n"
         << render_raw_samples(evidence.memory_bandwidth.samples, "      ")
         << "    }\n"
         << "  }\n";
  return output.str();
}

} // namespace

std::string render_report(const RoofProbeEvidence &evidence) {
  std::ostringstream output;
  output << "{\n"
         << "  \"schema_version\": \"2.0\",\n"
         << "  \"policy_id\": \"diagnostic_rocm_roofs_v1\",\n"
         << "  \"evidence_kind\": \"executed_probe\",\n"
         << "  \"session_id\": " << json_string(evidence.session_id) << ",\n"
         << render_binding(evidence.execution_binding)
         << render_measurement_binding(evidence) << render_compute(evidence)
         << render_bandwidth(evidence) << "}\n";
  return output.str();
}

void write_report_atomically(const std::filesystem::path &report_path,
                             const RoofProbeEvidence &evidence) {
  const std::filesystem::path executable_path =
      evidence.execution_binding.executable.executed_absolute_path;
  if (std::filesystem::weakly_canonical(report_path) == executable_path) {
    throw ProbeError(
        "roof report path must not overwrite the probe executable");
  }
  const std::string serialized = render_report(evidence);
  publish_new_file_atomically(report_path, serialized);
}

} // namespace kamerton::roof_probe
