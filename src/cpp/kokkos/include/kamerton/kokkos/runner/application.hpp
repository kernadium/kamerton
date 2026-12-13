#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "kamerton/artifacts/publication.hpp"

namespace kamerton::kokkos::runner {

/** Engine-owned outcome; shared publication only carries supplied bytes. */
class ExecutionResult final {
public:
  ExecutionResult(std::uint8_t exit_code, std::vector<std::byte> report,
                  std::vector<artifacts::ArtifactPayload> outputs);
  [[nodiscard]] std::uint8_t exit_code() const noexcept { return exit_code_; }
  [[nodiscard]] std::span<const std::byte> report_bytes() const noexcept {
    return report_;
  }
  [[nodiscard]] std::span<const artifacts::ArtifactPayload>
  outputs() const noexcept {
    return outputs_;
  }

private:
  std::uint8_t exit_code_;
  std::vector<std::byte> report_;
  std::vector<artifacts::ArtifactPayload> outputs_;
};

struct ProtocolFailure final {
  std::uint8_t exit_code;
  std::string reason_code;
  std::string message;
  std::optional<std::string> reached_route = std::nullopt;
};

/** The same Kokkos-owned typed failure mapping for ordinary dispatch and
 * prepared operations; success creates no intermediate report. */
[[nodiscard]] std::optional<ExecutionResult>
guard_request_operation(const contracts::protocol::RunnerRequest &request,
                        const std::function<void()> &operation);

[[nodiscard]] ExecutionResult
failure_result(const contracts::protocol::RunnerRequest &request,
               ProtocolFailure failure);

/** Ordinary outcome, before any filesystem publication. Capability evidence
 * requires the actual invoking argv; other verbs do not consume it. */
[[nodiscard]] ExecutionResult
execute_request(const contracts::protocol::RunnerRequest &request,
                std::span<const artifacts::ArtifactPayload> inputs,
                std::span<const std::string> producer_argv = {});

} // namespace kamerton::kokkos::runner
