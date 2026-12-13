#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

[[nodiscard]] ExecutionBinding
capture_execution_binding(const std::filesystem::path &repository_root,
                          const std::filesystem::path &evidence_root,
                          std::int32_t device_ordinal);
[[nodiscard]] std::string execution_binding_digest(
    const ExecutableIdentity &executable, const DeviceIdentity &device,
    const RuntimeIdentity &runtime, std::string_view source_json);
struct MeasurementBindingInput final {
  std::string_view session_id;
  std::string_view execution_binding_sha256;
  ProbeSettings settings;
};
[[nodiscard]] std::string
measurement_binding_digest(const MeasurementBindingInput &input);
void require_runtime_libraries_unchanged(const RuntimeIdentity &runtime);

} // namespace kamerton::roof_probe
