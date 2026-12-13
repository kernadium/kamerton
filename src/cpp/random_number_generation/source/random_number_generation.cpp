#include "kamerton/random_number_generation/random_number_generation.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "kamerton/determinism/normal_sampling.hpp"
#include "kamerton/determinism/philox4x32.hpp"
#include "kamerton/determinism/stream_constants.hpp"
#include "kamerton/determinism/uniform_conversion.hpp"

namespace kamerton::random_number_generation {
namespace {

constexpr std::string_view maximum_word_offset = "73786976294838206463";

[[nodiscard]] constexpr bool is_in_range(std::uint64_t value,
                                         std::uint64_t minimum,
                                         std::uint64_t maximum) noexcept {
  return value >= minimum && value <= maximum;
}

template <std::size_t Count>
[[nodiscard]] constexpr bool
contains(const std::array<std::uint64_t, Count> &values,
         std::uint64_t candidate) noexcept {
  return std::ranges::find(values, candidate) != values.end();
}

[[nodiscard]] constexpr bool
is_registered_stream(std::uint64_t stream_id) noexcept {
  namespace constants = determinism::stream_constants;
  return is_in_range(stream_id, constants::parameter_uniform_base,
                     constants::parameter_uniform_maximum) ||
         is_in_range(stream_id, constants::normal_base,
                     constants::normal_maximum) ||
         contains(constants::input_streams, stream_id) ||
         contains(constants::target_streams, stream_id) ||
         is_in_range(stream_id, constants::neuron_reset_base,
                     constants::neuron_reset_maximum) ||
         is_in_range(stream_id, constants::case_generation_base,
                     constants::case_generation_maximum);
}

void require_canonical_unsigned_decimal(std::string_view value) {
  if (value.empty()) {
    throw RandomInputError("word_offset must not be empty");
  }
  if (value.size() > 1U && value.front() == '0') {
    throw RandomInputError("word_offset must be canonical unsigned decimal");
  }
  for (const char character : value) {
    if (character < '0' || character > '9') {
      throw RandomInputError("word_offset must be canonical unsigned decimal");
    }
  }
  if (value.size() > maximum_word_offset.size() ||
      (value.size() == maximum_word_offset.size() &&
       value > maximum_word_offset)) {
    throw RandomInputError("word_offset must be in [0, 2^66)");
  }
}

[[nodiscard]] std::pair<std::uint64_t, std::uint8_t>
decode_word_offset(std::string_view canonical_decimal) {
  require_canonical_unsigned_decimal(canonical_decimal);

  std::string quotient;
  quotient.reserve(canonical_decimal.size());
  unsigned int remainder = 0U;
  for (const char character : canonical_decimal) {
    const unsigned int digit = static_cast<unsigned int>(character - '0');
    const unsigned int current = (remainder * 10U) + digit;
    const unsigned int quotient_digit = current / 4U;
    remainder = current % 4U;
    if (!quotient.empty() || quotient_digit != 0U) {
      quotient.push_back(static_cast<char>('0' + quotient_digit));
    }
  }
  if (quotient.empty()) {
    quotient = "0";
  }

  std::uint64_t block_counter = 0U;
  const char *const quotient_end = std::to_address(quotient.end());
  const auto [end, error] =
      std::from_chars(quotient.data(), quotient_end, block_counter);
  if (error != std::errc{} || end != quotient_end) {
    throw RandomInputError("word_offset block counter is outside unsigned-64");
  }
  return {block_counter, static_cast<std::uint8_t>(remainder)};
}

void validate_word_range(WordOffset start, std::size_t word_count) {
  if (word_count == 0U) {
    return;
  }
  const std::size_t additional_words = word_count - 1U;
  if (!std::in_range<std::uint64_t>(additional_words)) {
    throw RandomInputError("word range exceeds unsigned-66 address space");
  }
  const std::uint64_t additional = static_cast<std::uint64_t>(additional_words);
  const std::uint64_t complete_blocks = additional / 4U;
  const std::uint64_t lane_sum =
      static_cast<std::uint64_t>(start.lane()) + (additional % 4U);
  const std::uint64_t carry = lane_sum / 4U;
  if (complete_blocks > std::numeric_limits<std::uint64_t>::max() - carry) {
    throw RandomInputError("word range exceeds unsigned-66 address space");
  }
  const std::uint64_t block_advance = complete_blocks + carry;
  if (start.block_counter() >
      std::numeric_limits<std::uint64_t>::max() - block_advance) {
    throw RandomInputError("word range exceeds unsigned-66 address space");
  }
}

[[nodiscard]] determinism::PhiloxBlock
philox_block(const RandomStream &stream, std::uint64_t block_counter) noexcept {
  const determinism::PhiloxBlock counter{
      .word_zero = static_cast<std::uint32_t>(block_counter),
      .word_one = static_cast<std::uint32_t>(block_counter >> 32U),
      .word_two = static_cast<std::uint32_t>(stream.stream_id()),
      .word_three = static_cast<std::uint32_t>(stream.stream_id() >> 32U),
  };
  return determinism::philox4x32_10(
      counter, static_cast<std::uint32_t>(stream.seed()),
      static_cast<std::uint32_t>(stream.seed() >> 32U));
}

// Random access keeps block counter before the separately bounded lane. Owner:
// CPP shared. NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] std::uint32_t word_at(const RandomStream &stream,
                                    std::uint64_t block_counter,
                                    std::uint8_t lane) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return philox_block(stream, block_counter).word(lane);
}

} // namespace

// Offset construction preserves counter then lane, with explicit lane
// admission. Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
WordOffset::WordOffset(std::uint64_t block_counter, std::uint8_t lane)
    : block_counter_(block_counter), lane_(lane) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (lane_ > determinism::stream_constants::maximum_lane) {
    throw RandomInputError("lane must be in [0, 3]");
  }
}

WordOffset::WordOffset(std::string_view canonical_decimal) {
  const auto [block_counter, lane] = decode_word_offset(canonical_decimal);
  block_counter_ = block_counter;
  lane_ = lane;
}

RandomStream construct_stream(std::uint64_t stream_id, std::uint64_t seed) {
  if (!is_registered_stream(stream_id)) {
    throw RandomInputError("stream_id is not assigned by PRNG-001 or SCEN-001");
  }
  return RandomStream(stream_id, seed);
}

std::vector<std::uint32_t> generate_words(const RandomStream &stream,
                                          WordOffset start,
                                          std::size_t word_count) {
  validate_word_range(start, word_count);
  const std::vector<std::uint32_t> extent_probe;
  if (word_count > extent_probe.max_size()) {
    throw RandomInputError(
        "word count cannot be represented by one output vector");
  }

  std::vector<std::uint32_t> words(word_count);
  std::uint64_t block_counter = start.block_counter();
  std::uint8_t lane = start.lane();
  for (std::size_t index = 0U; index < word_count; ++index) {
    words[index] = word_at(stream, block_counter, lane);
    if (index + 1U < word_count) {
      if (lane == determinism::stream_constants::maximum_lane) {
        lane = 0U;
        ++block_counter;
      } else {
        ++lane;
      }
    }
  }
  return words;
}

float uniform_fraction(std::uint32_t word) noexcept {
  return determinism::uniform_fraction(word);
}

std::optional<float> normal_attempt_candidate(std::uint64_t block_counter,
                                              const RandomStream &stream,
                                              std::uint32_t attempt) {
  const determinism::PhiloxBlock words = philox_block(stream, block_counter);
  const std::uint8_t first_lane =
      (attempt % 2U) == 0U ? std::uint8_t{0U} : std::uint8_t{2U};
  return determinism::polar_normal_candidate(
      words.word(first_lane),
      words.word(static_cast<std::uint8_t>(first_lane + 1U)));
}

} // namespace kamerton::random_number_generation
