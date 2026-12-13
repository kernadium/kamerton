#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/cryptography/sha256.hpp"

TEST_CASE("Should preserve fingerprint framing when shared byte updates "
          "encode dimension and binary32 boundaries") {
  // Given: explicit expected decimal framing and little-endian IEEE words.
  namespace cryptography = kamerton::cryptography;
  const std::array<std::uint64_t, 3U> dimensions{
      0U, 1U, std::numeric_limits<std::uint64_t>::max()};
  const std::array values{0.0F, std::bit_cast<float>(0x8000'0000U), 1.0F};
  constexpr std::string_view text = "parameters:0,1,18446744073709551615";
  constexpr std::array<std::byte, 12U> words{
      std::byte{0U}, std::byte{0U}, std::byte{0U},    std::byte{0U},
      std::byte{0U}, std::byte{0U}, std::byte{0U},    std::byte{0x80U},
      std::byte{0U}, std::byte{0U}, std::byte{0x80U}, std::byte{0x3fU}};
  cryptography::Sha256 expected;
  expected.update(std::as_bytes(std::span(text)));
  expected.update(words);
  // When: the existing parameter fingerprint's three primitives are composed.
  cryptography::Sha256 actual;
  cryptography::update_fingerprint_text(actual, "parameters:");
  cryptography::update_decimal_dimensions(actual, dimensions);
  cryptography::update_binary32_values(actual, values);
  const auto before_empty = actual.finalize_hex();
  cryptography::update_decimal_dimensions(actual, {});
  cryptography::update_binary32_values(actual, {});
  // Then: the full uint64 value, negative zero and field order retain bytes.
  CHECK(actual.finalize_hex() == expected.finalize_hex());
  CHECK(actual.finalize_hex() == before_empty);
}

TEST_CASE("Should reject mismatched lengths and altered bytes when digests are "
          "compared in constant time") {
  // Given: one valid 64-character lowercase SHA-256 digest, a mutated digest,
  // and a shorter string.
  const std::string valid(64U, 'a');
  std::string altered = valid;
  altered.back() = 'b';

  // When: constant-time equality checks matching, mutated, and unequal-length
  // inputs.
  const bool exact_match =
      kamerton::cryptography::constant_time_equal(valid, valid);
  const bool mutated_match =
      kamerton::cryptography::constant_time_equal(valid, altered);
  const bool short_match =
      kamerton::cryptography::constant_time_equal(valid, "short");

  // Then: only exact byte-and-length matches return true.
  CHECK(exact_match);
  CHECK_FALSE(mutated_match);
  CHECK_FALSE(short_match);
}
