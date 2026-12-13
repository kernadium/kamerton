#include "kamerton/cryptography/sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace kamerton::cryptography {
namespace {

constexpr std::array<std::uint32_t, 64U> round_constants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU,
    0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U,
    0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,
    0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U,
    0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U,
    0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U, 0x1e376c08U,
    0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU,
    0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

[[nodiscard]] std::string
lowercase_hexadecimal(std::span<const std::byte> digest) {
  constexpr std::array hexadecimal{
      '0', '1', '2', '3', '4', '5', '6', '7',
      '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
  };
  std::string result(digest.size() * 2U, '0');
  for (std::size_t byte_index = 0U; byte_index < digest.size(); ++byte_index) {
    const std::uint8_t value =
        std::to_integer<std::uint8_t>(digest[byte_index]);
    result[byte_index * 2U] = hexadecimal[value >> 4U];
    result[(byte_index * 2U) + 1U] = hexadecimal[value & 0x0fU];
  }
  return result;
}

} // namespace

Sha256::Sha256() noexcept
    : state_{
          0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
          0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
      } {}

void Sha256::update(std::span<const std::byte> bytes) {
  constexpr std::uint64_t maximum_byte_count =
      std::numeric_limits<std::uint64_t>::max() / 8U;
  if (bytes.size() > maximum_byte_count - total_byte_count_) {
    throw std::length_error("SHA-256 input is too large");
  }
  total_byte_count_ += static_cast<std::uint64_t>(bytes.size());

  std::size_t source_offset = 0U;
  if (pending_size_ != 0U) {
    const std::size_t copied =
        std::min(pending_.size() - pending_size_, bytes.size());
    std::copy_n(bytes.begin(), copied,
                std::span{pending_}.subspan(pending_size_).begin());
    pending_size_ += copied;
    source_offset += copied;
    if (pending_size_ == pending_.size()) {
      process_block(pending_);
      pending_size_ = 0U;
    }
    if (source_offset == bytes.size()) {
      return;
    }
  }

  while (bytes.size() - source_offset >= pending_.size()) {
    process_block(bytes.subspan(source_offset, pending_.size()));
    source_offset += pending_.size();
  }
  const std::size_t remainder = bytes.size() - source_offset;
  std::copy_n(bytes.subspan(source_offset).begin(), remainder,
              pending_.begin());
  pending_size_ = remainder;
}

void Sha256::process_block(std::span<const std::byte> block) noexcept {
  std::array<std::uint32_t, 64U> words{};
  for (std::size_t word_index = 0U; word_index < 16U; ++word_index) {
    const std::size_t offset = word_index * 4U;
    words[word_index] = (static_cast<std::uint32_t>(
                             std::to_integer<std::uint8_t>(block[offset]))
                         << 24U) |
                        (static_cast<std::uint32_t>(
                             std::to_integer<std::uint8_t>(block[offset + 1U]))
                         << 16U) |
                        (static_cast<std::uint32_t>(
                             std::to_integer<std::uint8_t>(block[offset + 2U]))
                         << 8U) |
                        static_cast<std::uint32_t>(
                            std::to_integer<std::uint8_t>(block[offset + 3U]));
  }
  for (std::size_t word_index = 16U; word_index < words.size(); ++word_index) {
    const std::uint32_t earlier = words[word_index - 15U];
    const std::uint32_t later = words[word_index - 2U];
    const std::uint32_t sigma_zero =
        std::rotr(earlier, 7) ^ std::rotr(earlier, 18) ^ (earlier >> 3U);
    const std::uint32_t sigma_one =
        std::rotr(later, 17) ^ std::rotr(later, 19) ^ (later >> 10U);
    words[word_index] = words[word_index - 16U] + sigma_zero +
                        words[word_index - 7U] + sigma_one;
  }

  std::uint32_t state_zero = state_[0];
  std::uint32_t state_one = state_[1];
  std::uint32_t state_two = state_[2];
  std::uint32_t state_three = state_[3];
  std::uint32_t state_four = state_[4];
  std::uint32_t state_five = state_[5];
  std::uint32_t state_six = state_[6];
  std::uint32_t state_seven = state_[7];
  for (std::size_t word_index = 0U; word_index < words.size(); ++word_index) {
    const std::uint32_t upper_sigma_one = std::rotr(state_four, 6) ^
                                          std::rotr(state_four, 11) ^
                                          std::rotr(state_four, 25);
    const std::uint32_t choice =
        (state_four & state_five) ^ ((~state_four) & state_six);
    const std::uint32_t temporary_one = state_seven + upper_sigma_one + choice +
                                        round_constants[word_index] +
                                        words[word_index];
    const std::uint32_t upper_sigma_zero = std::rotr(state_zero, 2) ^
                                           std::rotr(state_zero, 13) ^
                                           std::rotr(state_zero, 22);
    const std::uint32_t majority = (state_zero & state_one) ^
                                   (state_zero & state_two) ^
                                   (state_one & state_two);
    const std::uint32_t temporary_two = upper_sigma_zero + majority;
    state_seven = state_six;
    state_six = state_five;
    state_five = state_four;
    state_four = state_three + temporary_one;
    state_three = state_two;
    state_two = state_one;
    state_one = state_zero;
    state_zero = temporary_one + temporary_two;
  }
  state_[0] += state_zero;
  state_[1] += state_one;
  state_[2] += state_two;
  state_[3] += state_three;
  state_[4] += state_four;
  state_[5] += state_five;
  state_[6] += state_six;
  state_[7] += state_seven;
}

std::array<std::byte, 32U> Sha256::finalize_bytes() const {
  Sha256 finalized = *this;
  std::array<std::byte, 128U> final_blocks{};
  std::copy_n(finalized.pending_.begin(), finalized.pending_size_,
              final_blocks.begin());
  final_blocks[finalized.pending_size_] = std::byte{0x80};
  const std::size_t final_size = finalized.pending_size_ < 56U ? 64U : 128U;
  const std::uint64_t bit_count = finalized.total_byte_count_ * 8U;
  for (std::size_t byte_index = 0U; byte_index < 8U; ++byte_index) {
    const unsigned int shift =
        static_cast<unsigned int>((7U - byte_index) * 8U);
    final_blocks[final_size - 8U + byte_index] =
        static_cast<std::byte>((bit_count >> shift) & 0xffU);
  }
  finalized.process_block(std::span{final_blocks}.first(64U));
  if (final_size == 128U) {
    finalized.process_block(std::span{final_blocks}.subspan(64U, 64U));
  }

  std::array<std::byte, 32U> result{};
  for (std::size_t state_index = 0U; state_index < finalized.state_.size();
       ++state_index) {
    for (std::size_t byte_index = 0U; byte_index < 4U; ++byte_index) {
      const unsigned int shift =
          static_cast<unsigned int>((3U - byte_index) * 8U);
      result[(state_index * 4U) + byte_index] = static_cast<std::byte>(
          (finalized.state_[state_index] >> shift) & 0xffU);
    }
  }
  return result;
}

std::string Sha256::finalize_hex() const {
  const std::array<std::byte, 32U> digest = finalize_bytes();
  return lowercase_hexadecimal(digest);
}

std::string sha256_hex(std::span<const std::byte> bytes) {
  Sha256 digest;
  digest.update(bytes);
  return digest.finalize_hex();
}

bool is_lowercase_sha256(std::string_view value) noexcept {
  if (value.size() != 64U) {
    return false;
  }
  return std::ranges::all_of(value, [](char character) {
    return (character >= '0' && character <= '9') ||
           (character >= 'a' && character <= 'f');
  });
}

bool constant_time_equal(std::string_view left,
                         std::string_view right) noexcept {
  if (left.size() != right.size()) {
    return false;
  }
  unsigned int difference = 0U;
  for (std::size_t index = 0U; index < left.size(); ++index) {
    difference |=
        static_cast<unsigned int>(static_cast<unsigned char>(left[index]) ^
                                  static_cast<unsigned char>(right[index]));
  }
  return difference == 0U;
}

void update_fingerprint_text(Sha256 &digest, std::string_view value) {
  digest.update(std::as_bytes(std::span(value)));
}

void update_decimal_dimensions(Sha256 &digest,
                               std::span<const std::uint64_t> dimensions) {
  constexpr std::array<std::byte, 1U> comma{std::byte{','}};
  for (std::size_t axis = 0U; axis < dimensions.size(); ++axis) {
    if (axis != 0U) {
      digest.update(comma);
    }
    std::array<char, 20U> buffer{};
    static_assert(buffer.size() >=
                  std::numeric_limits<std::uint64_t>::digits10 + 1);
    const auto *const end =
        std::to_chars(buffer.begin(), buffer.end(), dimensions[axis]).ptr;
    update_fingerprint_text(
        digest, std::string_view(buffer).substr(
                    0U, static_cast<std::size_t>(end - buffer.begin())));
  }
}

std::array<std::byte, 4U> little_endian_binary32(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  return {
      static_cast<std::byte>(bits & 0xffU),
      static_cast<std::byte>((bits >> 8U) & 0xffU),
      static_cast<std::byte>((bits >> 16U) & 0xffU),
      static_cast<std::byte>((bits >> 24U) & 0xffU),
  };
}

void update_binary32_values(Sha256 &digest, std::span<const float> values) {
  for (const float value : values) {
    // Existing fingerprint representation: raw binary32 words, little endian.
    digest.update(little_endian_binary32(value));
  }
}

void update_parameter_fingerprint_entry(
    Sha256 &digest, std::string_view canonical_name,
    std::span<const std::uint64_t> dimensions, std::span<const float> values) {
  constexpr std::array<std::byte, 1U> separator{std::byte{0}};
  update_fingerprint_text(digest, canonical_name);
  digest.update(separator);
  update_decimal_dimensions(digest, dimensions);
  digest.update(separator);
  update_binary32_values(digest, values);
}

} // namespace kamerton::cryptography
