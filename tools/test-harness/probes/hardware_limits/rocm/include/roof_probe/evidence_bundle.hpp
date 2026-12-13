#pragma once

#include <filesystem>

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

struct ExecutableEvidencePaths final {
  std::filesystem::path repository_root;
  std::filesystem::path evidence_root;
  std::filesystem::path executable_source;
};

[[nodiscard]] ExecutableIdentity
retain_executable_evidence(const ExecutableEvidencePaths &paths);

void require_executable_evidence_unchanged(
    const std::filesystem::path &repository_root,
    const ExecutableIdentity &executable,
    const std::filesystem::path &executable_source);

} // namespace kamerton::roof_probe
