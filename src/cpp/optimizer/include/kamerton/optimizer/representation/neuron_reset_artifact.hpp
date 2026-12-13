#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/optimizer_reset.hpp"

namespace kamerton::optimizer::representation {

enum class ArtifactErrorCode : std::uint8_t {
  invalid_artifact,
  extent_unrepresentable,
};

class ArtifactError final : public std::runtime_error {
public:
  ArtifactError(ArtifactErrorCode code, std::string_view message);

  [[nodiscard]] ArtifactErrorCode code() const noexcept { return code_; }

private:
  ArtifactErrorCode code_;
};

/** Render one checked u64 seed in the reset authority's fixed form. */
[[nodiscard]] std::string parameter_seed_identity(std::uint64_t seed);

/** Encode/decode the fixed ledger grammar without applying engine policy. */
[[nodiscard]] std::vector<std::byte>
encode_ledger(const contracts::optimizer_reset::Ledger &ledger);
[[nodiscard]] contracts::optimizer_reset::Ledger
decode_ledger(std::span<const std::byte> bytes,
              std::uint64_t expected_byte_count,
              std::string_view expected_sha256);

/** Authenticate and privately decode one exact little-endian fp32 payload. */
[[nodiscard]] std::vector<float> authenticate_tensor_material(
    const contracts::optimizer_reset::TensorMaterialView &material,
    const contracts::optimizer_reset::TensorMaterialExpectation &expected);

/** Validate a reset material request's authority fields and OPT-AGE-001
 * selections against the admitted model configuration. */
void validate_reset_material_request(
    const configuration::ModelConfiguration &model,
    const contracts::optimizer_reset::MaterialRequest &request);

/** Authenticate a complete reset material response against its expected
 * request and decode all three projection slices per selection. */
[[nodiscard]] std::vector<contracts::optimizer_reset::AuthenticatedSlice>
authenticate_reset_material(
    const configuration::ModelConfiguration &model,
    const contracts::optimizer_reset::MaterialRequest &expected,
    const contracts::optimizer_reset::MaterialResult &result);

/** Bind one reset slice to its parameter name and exact fp32 payload. */
[[nodiscard]] std::string slice_sha256(std::string_view parameter_name,
                                       std::span<const float> values);

/** Encode a semantically validated event through the fixed schema grammar. */
[[nodiscard]] std::vector<std::byte>
encode_event(const contracts::optimizer_reset::Event &event,
             bool include_post_generation = true);

/** Authenticate and decode exact fixed-schema bytes, without engine policy. */
[[nodiscard]] contracts::optimizer_reset::Event
decode_event(std::span<const std::byte> bytes,
             std::uint64_t expected_byte_count,
             std::string_view expected_sha256);

} // namespace kamerton::optimizer::representation
