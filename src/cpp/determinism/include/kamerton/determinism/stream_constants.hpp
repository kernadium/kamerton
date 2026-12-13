#pragma once

#include <array>
#include <cstdint>

namespace kamerton::determinism::stream_constants {

// Frozen PRNG-001 and SCEN-001 numeric assignments. This family
// leaf deliberately carries values only; each engine owns registry decisions
// and address traversal.
inline constexpr std::uint64_t parameter_uniform_base =
    0x1000'0000'0000'0000ULL;
inline constexpr std::uint64_t parameter_uniform_maximum =
    parameter_uniform_base + 300'000'001ULL;
inline constexpr std::uint64_t normal_base = 0x1800'0000'0000'0000ULL;
inline constexpr std::uint64_t normal_maximum = 0x1800'0008'f0d1'80ffULL;
inline constexpr std::array<std::uint64_t, 4U> input_streams{
    0x2000'0000'0000'0000ULL,
    0x2000'0000'0000'0003ULL,
    0x2000'0000'0000'0004ULL,
    0x2000'0000'0000'0006ULL,
};
inline constexpr std::array<std::uint64_t, 5U> target_streams{
    0x3000'0000'0000'0000ULL, 0x3000'0000'0000'0001ULL,
    0x3000'0000'0000'0003ULL, 0x3000'0000'0000'0004ULL,
    0x3000'0000'0000'0006ULL,
};
inline constexpr std::uint64_t neuron_reset_base = 0x4000'0000'0000'0000ULL;
inline constexpr std::uint64_t neuron_reset_maximum = 0x4fff'fffd'2d8c'bcffULL;
inline constexpr std::uint64_t case_generation_base = 0x5000'0000'0000'0000ULL;
inline constexpr std::uint64_t case_generation_maximum =
    case_generation_base + 6ULL;
inline constexpr std::uint8_t maximum_lane = 3U;

} // namespace kamerton::determinism::stream_constants
