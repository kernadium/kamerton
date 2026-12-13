#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kamerton::artifacts {

enum class ArtifactErrorCode : std::uint8_t {
  invalid_artifact,
  output_set_mismatch,
  output_commit_failed,
};

class ArtifactError final : public std::runtime_error {
public:
  ArtifactError(ArtifactErrorCode code, std::string_view message)
      : std::runtime_error(std::string(message)), code_(code) {}
  [[nodiscard]] ArtifactErrorCode code() const noexcept { return code_; }

private:
  ArtifactErrorCode code_;
};

} // namespace kamerton::artifacts
