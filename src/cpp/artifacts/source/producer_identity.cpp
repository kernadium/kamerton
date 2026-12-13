#include "kamerton/artifacts/filesystem.hpp"

#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

#include <gnu/libc-version.h>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::artifacts {
namespace {
namespace wire = contracts::protocol::detail;

using configuration::json_fields::text;

struct ToolchainVersion final {
  std::string_view name;
  std::string_view value;
};

[[nodiscard]] wire::JsonValue version(const ToolchainVersion &entry) {
  wire::JsonObject object;
  object.names = {"name", "version"};
  object.values.push_back(text(entry.name));
  object.values.push_back(text(entry.value));
  return {.storage = std::move(object)};
}

[[nodiscard]] std::string
standard_library_version(std::uint64_t maximum_bytes) {
  // Bind the loaded runtime image, not merely the compiler's header release.
  std::ifstream maps("/proc/self/maps");
  std::set<std::filesystem::path> libraries;
  std::string line;
  while (std::getline(maps, line)) {
    const auto start = line.find('/');
    if (start == std::string::npos) {
      continue;
    }
    const std::filesystem::path path(line.substr(start));
    if (path.filename().string().starts_with("libstdc++.so.")) {
      libraries.insert(path);
    }
  }
  if (!maps.eof() || libraries.size() != 1U) {
    throw std::runtime_error("cannot identify the loaded C++ runtime image");
  }
  const auto &path = *libraries.begin();
  return path.filename().string() + " sha256:" +
         cryptography::sha256_hex(read_bounded_file(path, maximum_bytes));
}

[[nodiscard]] wire::JsonValue
source_identity(const NativeProducerIdentity &identity) {
  wire::JsonValue::Array roots;
  for (const auto root : identity.source_roots) {
    roots.push_back(text(root));
  }
  wire::JsonObject source;
  source.names = {"commit", "tree", "roots"};
  source.values.push_back({.storage = nullptr});
  source.values.push_back(text(identity.source_tree));
  source.values.push_back({.storage = std::move(roots)});
  return {.storage = std::move(source)};
}
} // namespace

contracts::protocol::detail::JsonValue
native_producer_identity_json(const NativeProducerIdentity &identity) {
  wire::JsonObject implementation;
  implementation.names = {
      "projection_id",
      "family_id",
      "engine_id",
      "registered",
  };
  implementation.values.push_back(text("cpp"));
  implementation.values.push_back(text(identity.family_id));
  implementation.values.push_back(text(identity.engine_id));
  implementation.values.push_back({.storage = identity.registered});
  wire::JsonValue::Array toolchain;
  toolchain.push_back(version(
      {.name = identity.compiler_name, .value = identity.compiler_version}));
  if (!identity.clang_target_triple.empty()) {
    toolchain.push_back(version({
        .name = "clang_target_triple",
        .value = identity.clang_target_triple,
    }));
  }
  toolchain.push_back(
      version({.name = "glibc", .value = ::gnu_get_libc_version()}));
  toolchain.push_back(version({
      .name = "libstdc++",
      .value = standard_library_version(identity.maximum_artifact_bytes),
  }));
  wire::JsonObject locks;
  locks.names = {"files", "absence_reason"};
  locks.values.push_back({.storage = wire::JsonValue::Array{}});
  locks.values.push_back(text(identity.dependency_lock_absence_reason));
  auto artifacts = native_producer_build_artifacts_json(
      identity.receipt_path, identity.receipt_sha256,
      identity.maximum_artifact_bytes);
  wire::JsonObject producer;
  producer.names = {
      "implementation",   "source",          "toolchain",
      "dependency_locks", "build_artifacts",
  };
  producer.values.push_back({.storage = std::move(implementation)});
  producer.values.push_back(source_identity(identity));
  producer.values.push_back({.storage = std::move(toolchain)});
  producer.values.push_back({.storage = std::move(locks)});
  producer.values.push_back(std::move(artifacts));
  return {.storage = std::move(producer)};
}

} // namespace kamerton::artifacts
