#include "cpu_roof_probe/sha256.hpp"

namespace kamerton::cpu_roof_probe {

FileIdentity file_identity(const std::filesystem::path &path) {
  const auto observed =
      hardware_limits::authenticate_file(std::filesystem::canonical(path));
  return FileIdentity{
      .origin_absolute_path = observed.canonical_path,
      .evidence_repository_relative_path = "",
      .sha256 = observed.sha256,
      .byte_count = observed.byte_count,
  };
}

} // namespace kamerton::cpu_roof_probe
