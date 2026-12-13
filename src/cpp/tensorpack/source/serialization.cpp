#include "kamerton/tensorpack/serialization.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "kamerton/configuration/checked_arithmetic.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::tensorpack::serialization {
namespace {

// TENSORPACK-001: reflected CRC-32/ISO-HDLC, never the CRC32C instruction
// polynomial. Row0 advances one byte; each following row appends a zero byte.
constexpr std::uint32_t crc_reflected_polynomial = 0xedb8'8320U;
constexpr std::size_t crc_slices = 8U;
constexpr std::size_t byte_values = 256U;

constexpr auto make_crc_tables() noexcept {
  std::array<std::array<std::uint32_t, byte_values>, crc_slices> tables{};
  for (std::size_t entry = 0U; entry < byte_values; ++entry) {
    auto remainder = static_cast<std::uint32_t>(entry);
    for (int bit = 0; bit < 8; ++bit) {
      remainder = (remainder >> 1U) ^
                  (crc_reflected_polynomial & (0U - (remainder & 1U)));
    }
    tables[0U][entry] = remainder;
  }
  for (std::size_t entry = 0U; entry < byte_values; ++entry) {
    auto remainder = tables[0U][entry];
    for (std::size_t slice = 1U; slice < crc_slices; ++slice) {
      remainder = (remainder >> 8U) ^ tables[0U][remainder & 0xffU];
      tables[slice][entry] = remainder;
    }
  }
  return tables;
}

constexpr auto crc_tables = make_crc_tables();

std::uint32_t
crc_little_endian_word(std::span<const std::byte, 4U> bytes) noexcept {
  return std::to_integer<std::uint32_t>(bytes[0U]) |
         (std::to_integer<std::uint32_t>(bytes[1U]) << 8U) |
         (std::to_integer<std::uint32_t>(bytes[2U]) << 16U) |
         (std::to_integer<std::uint32_t>(bytes[3U]) << 24U);
}

} // namespace

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right) {
  return ::kamerton::configuration::checked_add_u64(left, right, [] {
    return TensorPackFormatError("TensorPack size arithmetic overflow");
  });
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right) {
  return ::kamerton::configuration::checked_multiply_u64(left, right, [] {
    return TensorPackFormatError("TensorPack size arithmetic overflow");
  });
}

std::uint64_t padding_for(std::uint64_t offset) noexcept {
  return (alignment - (offset % alignment)) % alignment;
}

bool unsigned_utf8_less(std::string_view left,
                        std::string_view right) noexcept {
  return std::ranges::lexicographical_compare(
      left, right, [](char left_byte, char right_byte) {
        return static_cast<unsigned char>(left_byte) <
               static_cast<unsigned char>(right_byte);
      });
}

// Wire writer orders cursor, integer value, then byte width.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void write_unsigned(std::span<std::byte> destination, std::size_t &offset,
                    std::uint64_t value, std::size_t width) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (width > sizeof(std::uint64_t) || offset > destination.size() ||
      width > destination.size() - offset) {
    throw TensorPackFormatError("internal TensorPack write overflow");
  }
  for (std::size_t byte_index = 0U; byte_index < width; ++byte_index) {
    destination[offset + byte_index] =
        static_cast<std::byte>((value >> (byte_index * 8U)) & 0xffU);
  }
  offset += width;
}

std::uint64_t read_unsigned(std::span<const std::byte> source,
                            std::size_t &offset, std::size_t width) {
  if (width > sizeof(std::uint64_t) || offset > source.size() ||
      width > source.size() - offset) {
    throw TensorPackFormatError("truncated TensorPack field");
  }
  std::uint64_t result = 0U;
  for (std::size_t byte_index = 0U; byte_index < width; ++byte_index) {
    result |= static_cast<std::uint64_t>(
                  std::to_integer<std::uint8_t>(source[offset + byte_index]))
              << (byte_index * 8U);
  }
  offset += width;
  return result;
}

std::vector<float> binary32_values(std::span<const std::byte> payload) {
  std::vector<float> values;
  values.reserve(payload.size() / sizeof(float));
  for_each_binary32(payload,
                    [&values](float value) { values.push_back(value); });
  return values;
}

std::vector<std::byte>
encode_little_endian_binary32(std::span<const float> values) {
  std::vector<std::byte> payload(values.size() * sizeof(float));
  for (std::size_t index = 0U; index < values.size(); ++index) {
    write_little_endian_u32(payload, index,
                            std::bit_cast<std::uint32_t>(values[index]));
  }
  return payload;
}

std::vector<std::byte> encode_little_endian_u64(std::uint64_t value) {
  std::vector<std::byte> payload(sizeof(std::uint64_t));
  std::size_t offset = 0U;
  write_unsigned(payload, offset, value, sizeof(std::uint64_t));
  return payload;
}

std::uint64_t
decode_little_endian_u64(std::span<const std::byte> payload) noexcept {
  std::uint64_t value = 0U;
  for (std::size_t byte = 0U; byte < sizeof(std::uint64_t); ++byte) {
    value |=
        static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(payload[byte]))
        << (byte * 8U);
  }
  return value;
}

std::uint32_t crc32_iso_hdlc(std::span<const std::byte> bytes) noexcept {
  std::uint32_t remainder = 0xffff'ffffU;
  while (bytes.size() >= crc_slices) {
    const auto low = crc_little_endian_word(bytes.first<4U>()) ^ remainder;
    const auto high = crc_little_endian_word(bytes.subspan<4U, 4U>());
    remainder =
        crc_tables[7U][low & 0xffU] ^ crc_tables[6U][(low >> 8U) & 0xffU] ^
        crc_tables[5U][(low >> 16U) & 0xffU] ^ crc_tables[4U][low >> 24U] ^
        crc_tables[3U][high & 0xffU] ^ crc_tables[2U][(high >> 8U) & 0xffU] ^
        crc_tables[1U][(high >> 16U) & 0xffU] ^ crc_tables[0U][high >> 24U];
    bytes = bytes.subspan(crc_slices);
  }
  for (const std::byte value : bytes) {
    remainder =
        (remainder >> 8U) ^
        crc_tables[0U]
                  [(remainder ^ std::to_integer<std::uint8_t>(value)) & 0xffU];
  }
  return remainder ^ 0xffff'ffffU;
}

std::string sha256_hex(std::span<const std::byte> bytes) {
  return cryptography::sha256_hex(bytes);
}

bool is_lowercase_sha256(std::string_view value) noexcept {
  return cryptography::is_lowercase_sha256(value);
}

bool sha256_equal(std::string_view left, std::string_view right) noexcept {
  return cryptography::constant_time_equal(left, right);
}

} // namespace kamerton::tensorpack::serialization
