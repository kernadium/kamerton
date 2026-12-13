#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "kamerton/contracts/protocol/request.hpp"

namespace kamerton::contracts::protocol {

inline constexpr std::string_view train_sequence_control_role =
    "train_sequence_control";
inline constexpr std::uint32_t maximum_train_session_work = 2147483647U;
inline constexpr std::uint32_t maximum_train_sequence_pairs = (4096U - 6U) / 2U;
inline constexpr std::string_view train_sequence_pair_bounds_error =
    "train sequence requires 1..2045 contiguous distinct step pairs";
inline constexpr std::string_view train_sequence_step_bounds_error =
    "train control requires canonical integer K <= step_count <= 2147483647";

/** Pure cyclic train wire grammar (kamerton.train-sequence-control/v1):
 * distinct K paired step_{ordinal}_{input,target} artifacts (1 <= K <= 2045)
 * and canonical session step_count K <= L <= 2147483647. Dispatch,
 * configuration, and execution stay local to each engine. */
[[nodiscard]] bool
has_train_sequence_control(std::span<const ArtifactReference> inputs) noexcept;
[[nodiscard]] bool
has_train_sequence_control(const RunnerRequest &request) noexcept;
[[nodiscard]] std::uint32_t
train_sequence_pair_count(std::span<const ArtifactReference> inputs);
[[nodiscard]] std::uint32_t
train_sequence_pair_count(const RunnerRequest &request);
[[nodiscard]] std::uint32_t
train_sequence_step_count(std::uint32_t pair_count,
                          std::span<const std::byte> control);

} // namespace kamerton::contracts::protocol
