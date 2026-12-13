#pragma once

#include <cstdint>

#include "kamerton/contracts/protocol/request.hpp"

namespace kamerton::contracts::protocol {

inline constexpr std::string_view forward_sequence_control_role =
    "forward_sequence_control";
inline constexpr std::string_view forward_sequence_control_schema =
    "kamerton.forward-sequence-control/v1";
// Contract: the ordinary single-request final-only-output N bound.
inline constexpr std::uint32_t maximum_forward_sequence_count = 4096U;
inline constexpr std::uint32_t maximum_forward_session_work = 2147483647U;
enum class ForwardSequenceMode : std::uint8_t { exact, session_maximum };
// Existing conservative training-derived K bound; not a mathematical N limit.
inline constexpr std::uint32_t maximum_forward_sequence_inputs =
    (4096U - 6U) / 2U;

/** Pure wire grammar only; dispatch, configuration and execution stay local.
 * Session mode is selected by the process host, never by a control field;
 * both modes retain the independent K-input inventory and K <= maximum. */
[[nodiscard]] bool has_forward_sequence_inputs(const RunnerRequest &request);
[[nodiscard]] std::vector<std::string_view>
forward_sequence_inputs(const RunnerRequest &request);
[[nodiscard]] std::uint32_t
forward_sequence_count(const RunnerRequest &request,
                       std::span<const std::byte> control,
                       ForwardSequenceMode mode = ForwardSequenceMode::exact);

} // namespace kamerton::contracts::protocol
