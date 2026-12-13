#pragma once

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/hip/runner/process.hpp"
#include "kamerton/runner/train_session_cursor.hpp"

namespace kamerton::hip::runner {
[[nodiscard]] int run_session_process(
    std::span<const std::string_view> arguments,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit);
namespace detail {
[[nodiscard]] std::vector<::kamerton::artifacts::ArtifactPayload>
read_process_inputs(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const std::filesystem::path &directory,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit,
    ::kamerton::runner::TrainSchedule train_schedule);
} // namespace detail
} // namespace kamerton::hip::runner
