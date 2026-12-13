#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "kamerton/contracts/protocol/request.hpp"

namespace kamerton::artifacts {

using contracts::protocol::ArtifactReference;
using contracts::protocol::OutputDeclaration;
using contracts::protocol::RunnerRequest;

class ArtifactPayload final {
public:
  ArtifactPayload(ArtifactReference reference, std::vector<std::byte> bytes);
  ArtifactPayload(const OutputDeclaration &declaration,
                  std::vector<std::byte> bytes);

  [[nodiscard]] const ArtifactReference &reference() const noexcept {
    return reference_;
  }
  [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
    return bytes_;
  }

private:
  ArtifactReference reference_;
  std::vector<std::byte> bytes_;
};

struct PublicationLocations final {
  std::filesystem::path request_directory;
  std::filesystem::path report_destination;
};

class PublicationPlan final {
public:
  PublicationPlan(const RunnerRequest &request,
                  const PublicationLocations &locations);

  [[nodiscard]] const RunnerRequest &request() const noexcept {
    return request_;
  }
  [[nodiscard]] const std::filesystem::path &output_directory() const noexcept {
    return output_directory_;
  }
  [[nodiscard]] const std::filesystem::path &
  report_destination() const noexcept {
    return report_destination_;
  }
  [[nodiscard]] std::span<const std::filesystem::path>
  output_destinations() const noexcept {
    return output_destinations_;
  }

private:
  RunnerRequest request_;
  std::filesystem::path output_directory_;
  std::filesystem::path report_destination_;
  std::vector<std::filesystem::path> output_destinations_;
};

class ArtifactWrite final {
public:
  ArtifactWrite(std::filesystem::path destination, std::vector<std::byte> bytes,
                bool report);

  [[nodiscard]] const std::filesystem::path &destination() const noexcept {
    return destination_;
  }
  [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
    return bytes_;
  }
  [[nodiscard]] bool is_report() const noexcept { return report_; }

private:
  std::filesystem::path destination_;
  std::vector<std::byte> bytes_;
  bool report_;
};

class ArtifactWriteReceipt final {
public:
  ArtifactWriteReceipt(std::filesystem::path destination,
                       std::uint64_t byte_count, std::string sha256);

  [[nodiscard]] const std::filesystem::path &destination() const noexcept {
    return destination_;
  }
  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

private:
  std::filesystem::path destination_;
  std::uint64_t byte_count_;
  std::string sha256_;
};

class ArtifactWriter {
public:
  ArtifactWriter() = default;
  ArtifactWriter(const ArtifactWriter &) = delete;
  ArtifactWriter(ArtifactWriter &&) = delete;
  ArtifactWriter &operator=(const ArtifactWriter &) = delete;
  ArtifactWriter &operator=(ArtifactWriter &&) = delete;
  virtual ~ArtifactWriter() = default;

  [[nodiscard]] virtual bool
  exists(const std::filesystem::path &destination) const = 0;

  /**
   * Stages and verifies the complete ordered set, rechecks containment and
   * symlink ancestry, publishes every final path create-once, and commits the
   * report write last. Failure recovery touches only transaction-owned paths.
   */
  [[nodiscard]] virtual std::vector<ArtifactWriteReceipt>
  publish_create_once(const std::filesystem::path &output_directory,
                      std::span<const ArtifactWrite> writes) = 0;
};

class PublicationReceipt final {
public:
  explicit PublicationReceipt(std::vector<ArtifactWriteReceipt> artifacts);

  [[nodiscard]] std::span<const ArtifactWriteReceipt>
  artifacts() const noexcept {
    return artifacts_;
  }

private:
  std::vector<ArtifactWriteReceipt> artifacts_;
};

/** Publishes supplied bytes create-once, with report last. The engine must
 * authenticate its report semantics and decide the outcome before this call;
 * this transaction owner neither constructs evidence nor interprets exits.
 */
[[nodiscard]] PublicationReceipt publish_artifacts(
    const PublicationPlan &plan, std::span<const ArtifactPayload> outputs,
    std::span<const std::byte> report_bytes, ArtifactWriter &writer);

} // namespace kamerton::artifacts
