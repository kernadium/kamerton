#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/tensor_value_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"
#include "kamerton/determinism/philox4x32.hpp"
#include "kamerton/random_number_generation/random_number_generation.hpp"

namespace philox = kamerton::determinism;
namespace rng = kamerton::random_number_generation;
namespace test_support = kamerton::test;

namespace {

using test_support::expect;

TEST_CASE("Should match official words when known answer vectors are used") {
  // Given: the official Random123 Philox4x32-10 known-answer vectors
  constexpr auto vectors =
      test_support::official_philox_kat_vectors<philox::PhiloxBlock>();

  // When: each counter and key pair is permuted
  // Then: all four result lanes match the published words
  for (const auto &vector : vectors) {
    expect(philox::philox4x32_10(vector.counter, vector.key_low,
                                 vector.key_high) == vector.expected,
           "official Philox vector mismatch: " + std::string(vector.case_id));
  }
}

TEST_CASE("Should preserve random access when word offset crosses a block") {
  // Given: a registered stream and a word range starting in lane three
  const rng::RandomStream stream =
      rng::construct_stream(0x1000'0000'0000'0001ULL, 0xa409'3822'299f'31d0ULL);
  // When: consecutive words cross into the following counter block
  const std::vector<std::uint32_t> words =
      rng::generate_words(stream, rng::WordOffset("3"), 3U);
  const std::vector<std::uint32_t> expected{
      0xf374'0983U,
      0x87e0'5ecbU,
      0x523f'ad64U,
  };
  // Then: random access preserves the exact lane and block transition
  expect(words == expected, "word-offset block transition mismatch");
}

TEST_CASE(
    "Should validate before allocation when unsigned 66 range is requested") {
  // Given: the maximum canonical unsigned-66 word address
  const rng::RandomStream stream =
      rng::construct_stream(0x1000'0000'0000'0000ULL, 0U);
  const rng::WordOffset maximum("73786976294838206463");
  // When: empty, overflowing, nonrepresentable, and noncanonical ranges are
  // requested
  // Then: only the valid empty maximum range is admitted
  expect(maximum.block_counter() == std::numeric_limits<std::uint64_t>::max(),
         "maximum word offset block mismatch");
  expect(maximum.lane() == 3U, "maximum word offset lane mismatch");
  expect(rng::generate_words(stream, maximum, 0U).empty(),
         "empty maximum range was not admitted");
  test_support::expect_throws<rng::RandomInputError>(
      [&stream, maximum] {
        static_cast<void>(rng::generate_words(stream, maximum, 2U));
      },
      "cross-boundary range was admitted");
  test_support::expect_throws<rng::RandomInputError>(
      [] { static_cast<void>(rng::WordOffset("00")); },
      "noncanonical word offset was admitted");
  test_support::expect_throws<rng::RandomInputError>(
      [] { static_cast<void>(rng::WordOffset("73786976294838206464")); },
      "out-of-range starting word offset was admitted");
  test_support::expect_throws<rng::RandomInputError>(
      [&stream] {
        static_cast<void>(
            rng::generate_words(stream, rng::WordOffset(0U, 0U),
                                std::numeric_limits<std::size_t>::max()));
      },
      "nonrepresentable output length was admitted");
  test_support::expect_throws<rng::RandomInputError>(
      [] { static_cast<void>(rng::WordOffset(0U, 4U)); },
      "invalid starting lane was admitted for an empty range");
}

struct StreamCase final {
  std::string_view case_id;
  std::uint64_t stream_id;
};

TEST_CASE("Should retain identity when registered stream is constructed") {
  struct StreamRange final {
    std::string_view prefix;
    std::uint64_t first;
    std::uint64_t last;
  };
  // Given: boundary and discrete assignments from every active stream class
  constexpr std::array<StreamRange, 4U> ranges{{
      {"parameter-uniform", 0x1000'0000'0000'0000ULL, 0x1000'0000'11e1'a301ULL},
      {"parameter-normal", 0x1800'0000'0000'0000ULL, 0x1800'0008'f0d1'80ffULL},
      {"neuron-reset", 0x4000'0000'0000'0000ULL, 0x4fff'fffd'2d8c'bcffULL},
      {"case-generation", 0x5000'0000'0000'0000ULL, 0x5000'0000'0000'0006ULL},
  }};
  constexpr std::array<StreamCase, 9U> discrete_streams{{
      {"input-zero", 0x2000'0000'0000'0000ULL},
      {"input-three", 0x2000'0000'0000'0003ULL},
      {"input-four", 0x2000'0000'0000'0004ULL},
      {"input-six", 0x2000'0000'0000'0006ULL},
      {"target-zero", 0x3000'0000'0000'0000ULL},
      {"target-one", 0x3000'0000'0000'0001ULL},
      {"target-three", 0x3000'0000'0000'0003ULL},
      {"target-four", 0x3000'0000'0000'0004ULL},
      {"target-six", 0x3000'0000'0000'0006ULL},
  }};
  constexpr std::uint64_t key = 0x0123'4567'89ab'cdefULL;
  const auto check_stream = [&](std::string_view case_id,
                                std::uint64_t stream_id) {
    const rng::RandomStream stream = rng::construct_stream(stream_id, key);
    expect(stream.stream_id() == stream_id,
           "registered stream identity mismatch: " + std::string(case_id));
    expect(stream.seed() == key,
           "registered stream key mismatch: " + std::string(case_id));
  };

  // When: each registered identity is constructed with the same key
  // Then: the immutable stream retains both exact numeric values
  for (const auto &range : ranges) {
    check_stream(std::string(range.prefix) + "-first", range.first);
    check_stream(std::string(range.prefix) + "-last", range.last);
  }
  for (const auto &entry : discrete_streams) {
    check_stream(entry.case_id, entry.stream_id);
  }
}

TEST_CASE("Should reject identity when stream is not registered") {
  // Given: boundary-adjacent and discrete values with no registry assignment
  constexpr std::array<StreamCase, 13U> vectors{{
      {"outside-domains", 0U},
      {"after-parameter-uniform", 0x1000'0000'11e1'a302ULL},
      {"before-parameter-normal", 0x17ff'ffff'ffff'ffffULL},
      {"after-parameter-normal", 0x1800'0008'f0d1'8100ULL},
      {"unassigned-input-one", 0x2000'0000'0000'0001ULL},
      {"unassigned-input-two", 0x2000'0000'0000'0002ULL},
      {"unassigned-input-five", 0x2000'0000'0000'0005ULL},
      {"unassigned-input-seven", 0x2000'0000'0000'0007ULL},
      {"unassigned-target-two", 0x3000'0000'0000'0002ULL},
      {"unassigned-target-five", 0x3000'0000'0000'0005ULL},
      {"unassigned-target-seven", 0x3000'0000'0000'0007ULL},
      {"unassigned-neuron-reset-tail", 0x4fff'fffd'2d8c'bd00ULL},
      {"after-case-generation", 0x5000'0000'0000'0007ULL},
  }};

  // When: public construction validates every unassigned identity
  // Then: no unregistered value becomes a raw word-generation surface
  for (const StreamCase &vector : vectors) {
    test_support::expect_throws<rng::RandomInputError>(
        [&vector] {
          static_cast<void>(rng::construct_stream(vector.stream_id, 0U));
        },
        "unregistered stream was admitted: " + std::string(vector.case_id));
  }
}

TEST_CASE("Should match frozen words when registered addresses are read") {
  // Given: registered streams at the frozen prefix, high-counter, and u66-tail
  // addresses
  const rng::RandomStream prefix =
      rng::construct_stream(0x1000'0000'0000'0000ULL, 0U);
  const rng::RandomStream high_counter =
      rng::construct_stream(0x1000'0000'0000'0000ULL, 0x0123'4567'89ab'cdefULL);

  // When: each exact address range is generated without mutable cursor state
  const std::vector<std::uint32_t> prefix_words =
      rng::generate_words(prefix, rng::WordOffset(0U, 0U), 4U);
  const std::vector<std::uint32_t> high_counter_words = rng::generate_words(
      high_counter, rng::WordOffset(0xdead'beef'cafe'babeULL, 0U), 4U);
  const std::vector<std::uint32_t> boundary_words = rng::generate_words(
      prefix, rng::WordOffset(std::numeric_limits<std::uint64_t>::max(), 2U),
      2U);

  // Then: stream, key, counter, lane, and carry mapping match the frozen words
  expect(prefix_words == std::vector<std::uint32_t>{0x587b'e05dU, 0xcceb'b3d7U,
                                                    0x5dd6'29efU, 0xbece'fe79U},
         "registered stream prefix mismatch");
  expect(high_counter_words ==
             std::vector<std::uint32_t>{0x81c7'18f0U, 0x3895'b068U,
                                        0xfe29'9b7fU, 0x560a'3460U},
         "registered high-counter address mismatch");
  expect(boundary_words ==
             std::vector<std::uint32_t>{0x41a3'3495U, 0x3ca5'c064U},
         "registered u66 boundary address mismatch");
}

TEST_CASE("Should match binary32 bits when full24 words are converted") {
  struct Vector final {
    std::string_view case_id;
    std::uint32_t word;
    std::uint32_t expected_bits;
  };
  // Given: full24 boundary words and their frozen binary32 results
  const std::vector<Vector> vectors{
      {"zero", 0x00000000U, 0x00000000U},
      {"discarded-low-byte-maximum", 0x000000ffU, 0x00000000U},
      {"first-retained-bit", 0x00000100U, 0x33800000U},
      {"one-half", 0x80000000U, 0x3f000000U},
      {"maximum-word", 0xffffffffU, 0x3f7fffffU},
  };
  // When: each word is converted to a closed-open uniform fraction
  // Then: its exact binary32 bits match the frozen conversion
  for (const Vector &vector : vectors) {
    const std::uint32_t observed =
        std::bit_cast<std::uint32_t>(rng::uniform_fraction(vector.word));
    expect(observed == vector.expected_bits,
           "full24 conversion mismatch: " + std::string(vector.case_id));
  }
}

} // namespace
