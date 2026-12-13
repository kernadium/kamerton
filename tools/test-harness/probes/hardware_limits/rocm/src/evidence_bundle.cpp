#include "roof_probe/evidence_bundle.hpp"

#include <filesystem>

#include "common.hpp"
#include "roof_probe/errors.hpp"

namespace kamerton::roof_probe {
namespace {

using hardware_limits::authenticate_file;
using hardware_limits::AuthenticatedFile;
using hardware_limits::is_repository_confined;

[[nodiscard]] std::filesystem::path
canonical_evidence_root(const ExecutableEvidencePaths &paths) {
  return hardware_limits::resolve_evidence_root({
      .repository_root = paths.repository_root,
      .evidence_root = paths.evidence_root,
      .label = "ROCm-roof",
      .require_absolute = false,
  });
}

[[nodiscard]] AuthenticatedFile
authenticate_source(const std::filesystem::path &source) {
  const std::filesystem::path requested =
      std::filesystem::absolute(source).lexically_normal();
  return authenticate_file(source, requested ==
                                       std::filesystem::path("/proc/self/exe"));
}

void require_matching_file(const AuthenticatedFile &observed,
                           const ExecutableIdentity &expected) {
  hardware_limits::require_matching_file(observed, expected.sha256,
                                         expected.byte_count);
}

void publish_or_authenticate(const std::filesystem::path &destination,
                             const AuthenticatedFile &source,
                             const ExecutableIdentity &expected) {
  hardware_limits::require_matching_file(source, expected.sha256,
                                         expected.byte_count);
  hardware_limits::retain_authenticated_file(destination, source);
}

} // namespace

ExecutableIdentity
retain_executable_evidence(const ExecutableEvidencePaths &paths) {
  const std::filesystem::path root =
      std::filesystem::canonical(paths.repository_root);
  const AuthenticatedFile source = authenticate_source(paths.executable_source);
  const std::filesystem::path executed_relative =
      source.canonical_path.lexically_relative(root);
  if (!is_repository_confined(executed_relative)) {
    throw ProbeError(
        "ROCm-roof executable must reside inside the declared repository root");
  }
  const std::filesystem::path store = canonical_evidence_root(paths);
  const std::filesystem::path destination = store / source.sha256;
  const std::filesystem::path evidence_relative =
      destination.lexically_relative(root);
  if (!is_repository_confined(evidence_relative)) {
    throw ProbeError("retained ROCm-roof executable escaped the repository");
  }
  const ExecutableIdentity identity{
      .executed_absolute_path = source.canonical_path,
      .executed_repository_relative_path = executed_relative.generic_string(),
      .evidence_repository_relative_path = evidence_relative.generic_string(),
      .sha256 = source.sha256,
      .byte_count = source.byte_count,
  };
  publish_or_authenticate(destination, source, identity);
  return identity;
}

void require_executable_evidence_unchanged(
    const std::filesystem::path &repository_root,
    const ExecutableIdentity &executable,
    const std::filesystem::path &executable_source) {
  const std::filesystem::path root =
      std::filesystem::canonical(repository_root);
  const AuthenticatedFile source = authenticate_source(executable_source);
  if (source.canonical_path != executable.executed_absolute_path ||
      source.canonical_path.lexically_relative(root).generic_string() !=
          executable.executed_repository_relative_path) {
    throw ProbeError(
        "ROCm-roof executed path changed before report publication");
  }
  require_matching_file(source, executable);
  const std::filesystem::path evidence =
      root /
      std::filesystem::path(executable.evidence_repository_relative_path);
  if (evidence.filename() != executable.sha256) {
    throw ProbeError("ROCm-roof retained executable path disagrees with its "
                     "content address");
  }
  require_matching_file(authenticate_file(evidence, false), executable);
}

} // namespace kamerton::roof_probe
