#include "../runner_internal.hpp"

#include <string>

#include "kamerton/artifacts/filesystem.hpp"
#include "producer_build.hpp"

namespace kamerton::hip::runner::detail {

JsonValue producer_identity() {
  if (!build::committed) {
    throw std::runtime_error(
        "gradient snapshot requires a build from committed current sources");
  }
  // Contract: retain the existing bounded producer build-artifact read ceiling.
  constexpr std::uint64_t maximum_build_artifact_bytes =
      512ULL * 1024ULL * 1024ULL;
  // Producer identity is the authoritative registered implementation identity,
  // not a selectable execution route or capability denominator position.
  return artifacts::native_producer_identity_json({
      .family_id = "cpp_hip",
      .engine_id = "cpp_hip",
      .registered = true,
      .compiler_name = build::compiler_name,
      .compiler_version =
          std::string(build::compiler_version) + " " + __VERSION__,
      .clang_target_triple = build::clang_target_triple,
      .source_tree = build::tree,
      .source_roots = build::roots,
      .dependency_lock_absence_reason =
          "This native CMake route consumes project-owned or Git-retained "
          "vendored sources and installed system toolchains; it has no "
          "package-manager lockfile.",
      .receipt_path = std::filesystem::path(build::receipt_path),
      .receipt_sha256 = build::receipt_sha256,
      .maximum_artifact_bytes = maximum_build_artifact_bytes,
  });
}

} // namespace kamerton::hip::runner::detail
