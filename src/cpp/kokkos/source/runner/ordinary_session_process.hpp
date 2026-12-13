#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/runner/application.hpp"
#include "kamerton/runner/train_session_cursor.hpp"

namespace kamerton::kokkos::runner {
[[nodiscard]] int
run_session_process(std::span<const std::string_view> arguments);
namespace detail {
[[nodiscard]] std::uint64_t
base_training_host_bytes(const configuration::AdmittedConfiguration &config);
[[nodiscard]] std::vector<artifacts::ArtifactPayload>
read_process_inputs(const contracts::protocol::RunnerRequest &request,
                    const configuration::AdmittedConfiguration &configuration,
                    const std::filesystem::path &directory,
                    ::kamerton::runner::TrainSchedule train_schedule,
                    std::optional<std::uint64_t> maximum_host_bytes);
} // namespace detail
} // namespace kamerton::kokkos::runner
