#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "kamerton/tensorpack/serialization.hpp"

namespace {

std::uint32_t bitwise_crc(std::span<const std::byte> bytes) noexcept {
  // The prior production implementation is an independent slow test oracle.
  std::uint32_t remainder = 0xffff'ffffU;
  for (const auto value : bytes) {
    remainder ^= std::to_integer<std::uint8_t>(value);
    for (int bit = 0; bit < 8; ++bit) {
      remainder = (remainder >> 1U) ^ (0xedb8'8320U & (0U - (remainder & 1U)));
    }
  }
  return remainder ^ 0xffff'ffffU;
}

std::vector<std::byte> random_bytes(std::size_t length) {
  std::mt19937 generator(0x123U);
  std::vector<std::byte> bytes(length);
  for (auto &value : bytes) {
    value = static_cast<std::byte>(generator() & 0xffU);
  }
  return bytes;
}

TEST_CASE(
    "Should preserve ISO-HDLC bytes when slicing tails and input alignment "
    "vary") {
  // Given: Deterministic byte data, including empty and every tail around 8.
  const auto storage = random_bytes(288U);
  constexpr std::array<std::size_t, 14U> lengths{
      0U, 1U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U, 255U, 256U, 257U};
  for (std::size_t alignment = 0U; alignment < 8U; ++alignment) {
    for (const auto length : lengths) {
      CAPTURE(alignment);
      CAPTURE(length);
      const auto bytes = std::span(storage).subspan(alignment, length);
      // When: The public helper processes an unaligned exact span.
      const auto actual =
          kamerton::tensorpack::serialization::crc32_iso_hdlc(bytes);
      // Then: Every bit equals the bitwise polynomial reference.
      CHECK(actual == bitwise_crc(bytes));
    }
  }
}

TEST_CASE("Should preserve a large random payload when full blocks and tails "
          "share the CRC path") {
  // Given: A bounded 4 MiB random payload with unaligned start and byte tails.
  constexpr std::size_t payload_bytes = 4U * 1024U * 1024U;
  const auto storage = random_bytes(payload_bytes + 16U);
  for (const std::size_t length :
       {payload_bytes - 1U, payload_bytes, payload_bytes + 1U}) {
    CAPTURE(length);
    const auto bytes = std::span(storage).subspan(3U, length);
    // When: the public helper computes the checksum across
    // boundaries.
    const auto actual =
        kamerton::tensorpack::serialization::crc32_iso_hdlc(bytes);
    // Then: every bit equals the baseline bitwise CRC implementation.
    CHECK(actual == bitwise_crc(bytes));
  }
}

} // namespace
