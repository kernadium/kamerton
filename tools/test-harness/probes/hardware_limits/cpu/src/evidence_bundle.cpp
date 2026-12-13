#include "cpu_roof_probe/evidence_bundle.hpp"

#include <filesystem>
#include <string>

#include "cpu_roof_probe/errors.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

using hardware_limits::is_repository_confined;

[[nodiscard]] std::filesystem::path
resolve_evidence_root(const ProbeSettings &settings) {
  return hardware_limits::resolve_evidence_root({
      .repository_root = settings.repository_root,
      .evidence_root = settings.evidence_root,
      .label = "CPU-roof",
      .require_absolute = true,
  });
}

[[nodiscard]] std::string read_bound_bytes(const FileIdentity &source) {
  const auto observed =
      hardware_limits::authenticate_file(source.origin_absolute_path);
  hardware_limits::require_matching_file(observed, source.sha256,
                                         source.byte_count);
  return observed.contents;
}

void require_retained_identity(const FileIdentity &source,
                               const std::filesystem::path &destination) {
  hardware_limits::require_matching_file(
      hardware_limits::authenticate_file(destination), source.sha256,
      source.byte_count);
}

} // namespace

void prepare_evidence_store(const ProbeSettings &settings) {
  static_cast<void>(resolve_evidence_root(settings));
}

FileIdentity retain_file_in_evidence_store(const ProbeSettings &settings,
                                           const FileIdentity &source) {
  const std::filesystem::path repository_root =
      std::filesystem::canonical(settings.repository_root);
  const std::filesystem::path evidence_root = resolve_evidence_root(settings);
  const std::filesystem::path destination = evidence_root / source.sha256;
  const std::filesystem::path evidence_relative =
      std::filesystem::relative(destination, repository_root);
  if (!is_repository_confined(evidence_relative)) {
    throw ProbeError("retained CPU-roof evidence escaped the repository");
  }
  if (!source.evidence_repository_relative_path.empty()) {
    if (source.evidence_repository_relative_path !=
        evidence_relative.generic_string()) {
      throw ProbeError(
          "CPU-roof retained evidence path disagrees with its content address");
    }
    require_retained_identity(source, destination);
    return source;
  }
  hardware_limits::retain_bound_file(destination, source.sha256,
                                     source.byte_count,
                                     source.origin_absolute_path);
  return FileIdentity{
      .origin_absolute_path = source.origin_absolute_path,
      .evidence_repository_relative_path = evidence_relative.generic_string(),
      .sha256 = source.sha256,
      .byte_count = source.byte_count,
  };
}

void require_unchanged_origin_receipts(const ExecutionBinding &binding) {
  const FileIdentity executable{
      .origin_absolute_path = binding.executable.executed_absolute_path,
      .evidence_repository_relative_path =
          binding.executable.evidence_repository_relative_path,
      .sha256 = binding.executable.sha256,
      .byte_count = binding.executable.byte_count,
  };
  static_cast<void>(read_bound_bytes(executable));
  static_cast<void>(read_bound_bytes(binding.runtime.blas_library));
  static_cast<void>(read_bound_bytes(binding.runtime.openmp_library));
}

} // namespace kamerton::cpu_roof_probe
