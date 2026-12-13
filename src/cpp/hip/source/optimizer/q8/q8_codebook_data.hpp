#pragma once

#include <array>
#include <cstdint>

#include "kamerton/contracts/q8_codebook_words.hpp"

namespace kamerton::hip::optimizer::detail {

// Retained payload authentication remains in this engine's q8_codebook.cpp.
inline constexpr auto signed_codebook_words =
    contracts::signed_q8_codebook_words<std::array<std::uint32_t, 256U>>();
inline constexpr auto unsigned_codebook_words =
    contracts::unsigned_q8_codebook_words<std::array<std::uint32_t, 256U>>();

} // namespace kamerton::hip::optimizer::detail
