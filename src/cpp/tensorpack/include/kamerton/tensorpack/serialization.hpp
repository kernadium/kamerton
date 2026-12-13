#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kamerton::tensorpack::serialization {

inline constexpr std::array<std::byte, 16> magic{
    std::byte{'k'}, std::byte{'a'}, std::byte{'m'}, std::byte{'e'},
    std::byte{'r'}, std::byte{'t'}, std::byte{'o'}, std::byte{'n'},
    std::byte{'_'}, std::byte{'t'}, std::byte{'p'}, std::byte{'k'},
    std::byte{0},   std::byte{0},   std::byte{0},   std::byte{0},
};
inline constexpr std::size_t file_header_size = 32U;
inline constexpr std::size_t record_header_size = 32U;
inline constexpr std::uint64_t alignment = 64U;

class TensorPackFormatError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

[[nodiscard]] std::uint64_t checked_add(std::uint64_t left,
                                        std::uint64_t right);
[[nodiscard]] std::uint64_t checked_multiply(std::uint64_t left,
                                             std::uint64_t right);
[[nodiscard]] std::uint64_t padding_for(std::uint64_t offset) noexcept;
[[nodiscard]] bool unsigned_utf8_less(std::string_view left,
                                      std::string_view right) noexcept;
void write_unsigned(std::span<std::byte> destination, std::size_t &offset,
                    std::uint64_t value, std::size_t width);
[[nodiscard]] std::uint64_t read_unsigned(std::span<const std::byte> source,
                                          std::size_t &offset,
                                          std::size_t width);

/** Decodes one little-endian binary32 record payload in order and hands each
 * value to `visit`, which may refuse it by throwing. A payload that ends
 * inside a value is a truncated field. */
template <typename Visit>
void for_each_binary32(std::span<const std::byte> payload, const Visit &visit) {
  for (std::size_t offset = 0U; offset < payload.size();) {
    const auto bits = static_cast<std::uint32_t>(
        read_unsigned(payload, offset, sizeof(std::uint32_t)));
    visit(std::bit_cast<float>(bits));
  }
}

/** Every binary32 value of one little-endian record payload, in order. */
[[nodiscard]] std::vector<float>
binary32_values(std::span<const std::byte> payload);

/** Writes one 32-bit unsigned word at `element_index` in little-endian byte
 * order. */
// Word writer orders destination, element index, then word bits.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
inline void write_little_endian_u32(std::span<std::byte> destination,
                                    std::size_t element_index,
                                    std::uint32_t bits) noexcept {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const std::size_t offset = element_index * sizeof(std::uint32_t);
  destination[offset] = static_cast<std::byte>(bits & 0xffU);
  destination[offset + 1U] = static_cast<std::byte>((bits >> 8U) & 0xffU);
  destination[offset + 2U] = static_cast<std::byte>((bits >> 16U) & 0xffU);
  destination[offset + 3U] = static_cast<std::byte>((bits >> 24U) & 0xffU);
}

/** Writes `words` into `destination` in little-endian byte order. */
inline void
write_little_endian_u32_words(std::span<const std::uint32_t> words,
                              std::span<std::byte> destination) noexcept {
  for (std::size_t index = 0U; index < words.size(); ++index) {
    write_little_endian_u32(destination, index, words[index]);
  }
}

/** Reads one 32-bit unsigned word at `element_index` in little-endian byte
 * order. */
[[nodiscard]] inline std::uint32_t
read_little_endian_u32_at(std::span<const std::byte> source,
                          std::size_t element_index) noexcept {
  const std::size_t offset = element_index * sizeof(std::uint32_t);
  return std::to_integer<std::uint32_t>(source[offset]) |
         (std::to_integer<std::uint32_t>(source[offset + 1U]) << 8U) |
         (std::to_integer<std::uint32_t>(source[offset + 2U]) << 16U) |
         (std::to_integer<std::uint32_t>(source[offset + 3U]) << 24U);
}

/** Encodes `values` as little-endian binary32 payload bytes. */
[[nodiscard]] std::vector<std::byte>
encode_little_endian_binary32(std::span<const float> values);

/** Encodes one 64-bit unsigned integer as 8 little-endian bytes. */
[[nodiscard]] std::vector<std::byte>
encode_little_endian_u64(std::uint64_t value);

/** Decodes one 64-bit unsigned integer from 8 little-endian bytes. */
[[nodiscard]] std::uint64_t
decode_little_endian_u64(std::span<const std::byte> payload) noexcept;

/** Reinterprets native little-endian storage bytes as a vector of `Element`. */
template <typename Element>
[[nodiscard]] inline std::vector<Element>
decode_little_endian_elements(std::span<const std::byte> storage) {
  std::vector<Element> values;
  values.reserve(storage.size() / sizeof(Element));
  for (std::size_t offset = 0U; offset < storage.size();
       offset += sizeof(Element)) {
    std::array<std::byte, sizeof(Element)> word{};
    std::ranges::copy(storage.subspan(offset, sizeof(Element)), word.begin());
    values.push_back(std::bit_cast<Element>(word));
  }
  return values;
}

/** CRC-32/ISO-HDLC over exact payload bytes. */
[[nodiscard]] std::uint32_t
crc32_iso_hdlc(std::span<const std::byte> bytes) noexcept;

/** Lowercase SHA-256 over exact complete-file bytes. */
[[nodiscard]] std::string sha256_hex(std::span<const std::byte> bytes);

/** Exact lowercase SHA-256 syntax required at the operation boundary. */
[[nodiscard]] bool is_lowercase_sha256(std::string_view value) noexcept;

/** Constant-time equality for two already validated SHA-256 hex identities. */
[[nodiscard]] bool sha256_equal(std::string_view left,
                                std::string_view right) noexcept;

} // namespace kamerton::tensorpack::serialization
