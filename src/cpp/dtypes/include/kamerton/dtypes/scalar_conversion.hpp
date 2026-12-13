#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "kamerton/dtypes/finite_validation.hpp"

namespace kamerton::dtypes {

/** Pure IEEE word observation before ordinary finite-value admission. The
 * production convert_scalar path uses this same RNE primitive. */
[[nodiscard]] std::uint32_t round_scalar_bits(std::uint64_t source_bits,
                                              Binary32Bits /*unused*/) noexcept;
[[nodiscard]] std::uint16_t round_scalar_bits(std::uint64_t source_bits,
                                              BFloat16Bits /*unused*/) noexcept;
[[nodiscard]] std::vector<std::uint32_t>
round_scalar_words(std::span<const std::uint64_t> source,
                   Binary32Bits /*route*/);
[[nodiscard]] std::vector<std::uint32_t>
round_scalar_words(std::span<const std::uint64_t> source,
                   BFloat16Bits /*route*/);

/** Direct IEEE-754 binary64 to binary32 round-to-nearest, ties-to-even. */
[[nodiscard]] std::uint32_t convert_scalar(std::uint64_t source_bits,
                                           Binary32Bits /*route*/);

/** Direct IEEE-754 binary64 to bfloat16 round-to-nearest, ties-to-even. */
[[nodiscard]] std::uint16_t convert_scalar(std::uint64_t source_bits,
                                           BFloat16Bits /*route*/);

} // namespace kamerton::dtypes
