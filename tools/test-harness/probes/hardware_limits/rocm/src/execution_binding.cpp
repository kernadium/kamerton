#include <string>
#include <string_view>

#include "roof_probe/errors.hpp"
#include "roof_probe/identity.hpp"
#include "roof_probe/sha256.hpp"

namespace kamerton::roof_probe {
namespace {

constexpr std::string_view binding_domain =
    "kamerton-diagnostic-rocm-execution-binding-v1";
constexpr std::string_view measurement_binding_domain =
    "kamerton-diagnostic-rocm-measurement-binding-v1";

void append_binding_field(std::string &serialized,
                          const std::string_view field) {
  if (field.contains('\0')) {
    throw ProbeError("roof-probe execution identity contains a NUL byte");
  }
  serialized.append(field);
  serialized.push_back('\0');
}

} // namespace

std::string execution_binding_digest(const ExecutableIdentity &executable,
                                     const DeviceIdentity &device,
                                     const RuntimeIdentity &runtime,
                                     std::string_view source_json) {
  std::string serialized;
  serialized.reserve(512);
  append_binding_field(serialized, binding_domain);
  append_binding_field(serialized,
                       executable.executed_repository_relative_path);
  append_binding_field(serialized,
                       executable.evidence_repository_relative_path);
  append_binding_field(serialized, executable.sha256);
  append_binding_field(serialized, std::to_string(executable.byte_count));
  append_binding_field(serialized, std::to_string(device.ordinal));
  append_binding_field(serialized, device.name);
  append_binding_field(serialized, device.architecture);
  append_binding_field(serialized, device.pci_bus_id);
  append_binding_field(serialized,
                       std::to_string(device.total_global_memory_bytes));
  append_binding_field(serialized, std::to_string(device.l2_cache_bytes));
  append_binding_field(serialized, std::to_string(runtime.hip_runtime_version));
  append_binding_field(serialized, std::to_string(runtime.hip_driver_version));
  append_binding_field(serialized, runtime.rocblas_version);
  append_binding_field(serialized, runtime.compiler_id);
  append_binding_field(serialized, runtime.compiler_version);
  append_binding_field(serialized, runtime.build_type);
  append_binding_field(serialized, runtime.kernel_release);
  append_binding_field(serialized, runtime.byte_order);
  for (const auto &library : {runtime.hip_library, runtime.rocblas_library}) {
    append_binding_field(serialized, library.loaded_absolute_path.string());
    append_binding_field(serialized, library.sha256);
    append_binding_field(serialized, std::to_string(library.byte_count));
  }
  append_binding_field(serialized, source_json);
  return sha256_text(serialized);
}

std::string measurement_binding_digest(const MeasurementBindingInput &input) {
  const ProbeSettings &settings = input.settings;
  std::string serialized;
  serialized.reserve(512);
  append_binding_field(serialized, measurement_binding_domain);
  append_binding_field(serialized, input.session_id);
  append_binding_field(serialized, input.execution_binding_sha256);
  append_binding_field(serialized,
                       std::to_string(settings.compute_dimensions.rows));
  append_binding_field(serialized,
                       std::to_string(settings.compute_dimensions.columns));
  append_binding_field(serialized,
                       std::to_string(settings.compute_dimensions.contraction));
  append_binding_field(serialized, std::to_string(settings.warmup_iterations));
  append_binding_field(serialized,
                       std::to_string(settings.compute_iterations_per_sample));
  append_binding_field(serialized, std::to_string(settings.sample_count));
  append_binding_field(serialized,
                       std::to_string(settings.bandwidth_buffer_bytes));
  append_binding_field(serialized, std::to_string(settings.warmup_iterations));
  append_binding_field(
      serialized, std::to_string(settings.bandwidth_iterations_per_sample));
  append_binding_field(serialized, std::to_string(settings.sample_count));
  append_binding_field(serialized, settings.operand_format);
  append_binding_field(serialized, "fp32");
  append_binding_field(serialized, settings.output_format);
  return sha256_text(serialized);
}

} // namespace kamerton::roof_probe
