#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kamerton/artifacts/publication.hpp"

namespace kamerton::hip::runner {

class ExecutionResult final {
public:
  ExecutionResult(std::uint8_t exit_code, std::vector<std::byte> report_bytes,
                  std::vector<::kamerton::artifacts::ArtifactPayload> outputs);

  [[nodiscard]] std::uint8_t exit_code() const noexcept { return exit_code_; }
  [[nodiscard]] std::span<const std::byte> report_bytes() const noexcept {
    return report_bytes_;
  }
  [[nodiscard]] std::span<const ::kamerton::artifacts::ArtifactPayload>
  outputs() const noexcept {
    return outputs_;
  }

private:
  std::uint8_t exit_code_;
  std::vector<std::byte> report_bytes_;
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs_;
};

/** Engine-owned report/outcome authentication precedes the shared transaction.
 */
[[nodiscard]] ::kamerton::artifacts::PublicationReceipt
publish_artifacts(const ::kamerton::artifacts::PublicationPlan &plan,
                  const ExecutionResult &result,
                  ::kamerton::artifacts::ArtifactWriter &writer);

} // namespace kamerton::hip::runner
