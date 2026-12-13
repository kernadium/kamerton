#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace kamerton::random_number_generation {

inline constexpr std::uint32_t maximum_normal_attempts = 256U;

class RandomInputError final : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

/** Checked unsigned-66 convenience address normalized to block and lane. */
class WordOffset final {
public:
  WordOffset(std::uint64_t block_counter, std::uint8_t lane);
  explicit WordOffset(std::string_view canonical_decimal);

  [[nodiscard]] std::uint64_t block_counter() const noexcept {
    return block_counter_;
  }
  [[nodiscard]] std::uint8_t lane() const noexcept { return lane_; }

  friend bool operator==(const WordOffset &, const WordOffset &) = default;

private:
  std::uint64_t block_counter_ = 0U;
  std::uint8_t lane_ = 0U;
};

/** Immutable validated numeric stream identity and seed. */
class RandomStream final {
public:
  [[nodiscard]] constexpr std::uint64_t seed() const noexcept { return seed_; }
  [[nodiscard]] constexpr std::uint64_t stream_id() const noexcept {
    return stream_id_;
  }

  friend bool operator==(const RandomStream &, const RandomStream &) = default;

private:
  friend RandomStream construct_stream(std::uint64_t stream_id,
                                       std::uint64_t seed);

  // Private construction preserves the frozen stream-id then seed API, covered
  // by Philox KATs. Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  constexpr RandomStream(std::uint64_t stream_id, std::uint64_t seed) noexcept
      : seed_(seed), stream_id_(stream_id) {}
  // NOLINTEND(bugprone-easily-swappable-parameters)

  std::uint64_t seed_;
  std::uint64_t stream_id_;
};

/** Constructs a stream only for a frozen PRNG-001 or SCEN-001 identity. */
[[nodiscard]] RandomStream construct_stream(std::uint64_t stream_id,
                                            std::uint64_t seed);

/** Generates a fresh word vector without ambient mutable cursor state. */
[[nodiscard]] std::vector<std::uint32_t>
generate_words(const RandomStream &stream, WordOffset start,
               std::size_t word_count);

/** Converts one raw word through the exact full24 closed-open mapping. */
[[nodiscard]] float uniform_fraction(std::uint32_t word) noexcept;

/** Evaluates one Marsaglia polar candidate from the attempt's lane pair. */
[[nodiscard]] std::optional<float>
normal_attempt_candidate(std::uint64_t block_counter,
                         const RandomStream &stream, std::uint32_t attempt);

/** Evaluates the finite 256-attempt normal window over caller-supplied
 * attempts. */
template <typename AttemptCandidate, typename ExhaustedError>
[[nodiscard]] float
sample_normal_window(const AttemptCandidate &attempt_candidate,
                     const ExhaustedError &exhausted_error) {
  for (std::uint32_t attempt = 0U; attempt < maximum_normal_attempts;
       ++attempt) {
    if (const std::optional<float> candidate = attempt_candidate(attempt);
        candidate.has_value()) {
      return *candidate;
    }
  }
  throw exhausted_error();
}

} // namespace kamerton::random_number_generation
