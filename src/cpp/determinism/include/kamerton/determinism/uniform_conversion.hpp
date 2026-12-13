#pragma once

#include <cstdint>

namespace kamerton::determinism {

/** PRNG-001 full24 closed-open conversion. */
[[nodiscard]] float uniform_fraction(std::uint32_t word) noexcept;

} // namespace kamerton::determinism
