#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::configuration {
class AdmittedConfiguration;
class ModelConfiguration;
class TensorShape;
class WorkloadConfiguration;
} // namespace kamerton::configuration

namespace kamerton::artifacts {

/** Reads one regular file without trusting its size as allocation authority. */
[[nodiscard]] std::vector<std::byte>
read_bounded_file(const std::filesystem::path &path,
                  std::uint64_t maximum_bytes);

/** Rehash one actual build artifact against its compiled identity and project
 * the existing producer artifact path/digest representation. */
[[nodiscard]] contracts::protocol::detail::JsonValue
verified_build_artifact_json(const std::filesystem::path &path,
                             std::string_view expected_sha256,
                             std::uint64_t maximum_bytes);

/** Actual running executable plus its compiled dependency receipt, in the
 * existing unique ordered producer artifact-group representation. */
[[nodiscard]] contracts::protocol::detail::JsonValue
native_producer_build_artifacts_json(const std::filesystem::path &receipt_path,
                                     std::string_view receipt_sha256,
                                     std::uint64_t maximum_bytes);

/** Engine-owned build fields; shared assembly never selects an engine or
 * treats these supplied source locators as independent attestation. */
struct NativeProducerIdentity final {
  std::string_view family_id;
  std::string_view engine_id;
  bool registered;
  std::string_view compiler_name;
  std::string compiler_version;
  std::string_view clang_target_triple;
  std::string_view source_tree;
  std::span<const std::string_view> source_roots;
  std::string_view dependency_lock_absence_reason;
  std::filesystem::path receipt_path;
  std::string_view receipt_sha256;
  std::uint64_t maximum_artifact_bytes;
};

/** Preserve the existing native producer representation, loaded runtime
 * identity and authenticated executable/receipt artifact group. */
[[nodiscard]] contracts::protocol::detail::JsonValue
native_producer_identity_json(const NativeProducerIdentity &identity);

struct PhaseSnapshotSpec final {
  const contracts::protocol::RunnerRequest *request;
  const configuration::AdmittedConfiguration *configuration;
  std::string_view parameter_generation_id;
  std::string_view parameter_fingerprint_sha256;
  const ArtifactPayload *payload;
  contracts::protocol::ContentIdentity input;
  std::optional<contracts::protocol::ContentIdentity> target;
  std::string_view producer_verb;
  contracts::protocol::detail::JsonValue producer;
  bool forward_cache;
};

/** Compose the canonical activation-cache or gradient-snapshot provenance JSON
 * object from admitted configuration, request, payload and producer identities.
 */
[[nodiscard]] contracts::protocol::detail::JsonValue
phase_snapshot_json(PhaseSnapshotSpec spec);

/** Expected source tensor shape (`[batch_size]` for `softmax_cross_entropy`
 * `"target"`, otherwise `[batch_size, width]`) under `workload` and `model`. */
[[nodiscard]] configuration::TensorShape
graph_source_tensor_shape(const configuration::WorkloadConfiguration &workload,
                          const configuration::ModelConfiguration &model,
                          std::string_view name);

/** Linux create-once publisher rooted at authenticated directory handles. */
class FilesystemArtifactWriter final : public ArtifactWriter {
public:
  [[nodiscard]] bool
  exists(const std::filesystem::path &destination) const override;
  [[nodiscard]] std::vector<ArtifactWriteReceipt>
  publish_create_once(const std::filesystem::path &output_directory,
                      std::span<const ArtifactWrite> writes) override;
};

} // namespace kamerton::artifacts
