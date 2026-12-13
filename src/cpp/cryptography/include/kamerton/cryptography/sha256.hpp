#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace kamerton::cryptography {

/** Incremental SHA-256 value with repeatable, non-mutating finalization. */
class Sha256 final {
public:
  Sha256() noexcept;

  /** Extends this value by the exact supplied bytes. */
  void update(std::span<const std::byte> bytes);

  /** Returns lowercase SHA-256 without consuming this value. */
  [[nodiscard]] std::string finalize_hex() const;

private:
  void process_block(std::span<const std::byte> block) noexcept;
  [[nodiscard]] std::array<std::byte, 32U> finalize_bytes() const;

  std::array<std::uint32_t, 8U> state_{};
  std::array<std::byte, 64U> pending_{};
  std::size_t pending_size_ = 0U;
  std::uint64_t total_byte_count_ = 0U;
};

/** Lowercase SHA-256 over the exact supplied bytes. */
[[nodiscard]] std::string sha256_hex(std::span<const std::byte> bytes);

/** Returns true when `value` is a 64-character lowercase hexadecimal SHA-256
 * digest. */
[[nodiscard]] bool is_lowercase_sha256(std::string_view value) noexcept;

/** Compares `left` and `right` in constant time when their lengths match. */
[[nodiscard]] bool constant_time_equal(std::string_view left,
                                       std::string_view right) noexcept;

/** Exact fingerprint framing primitives. Callers retain field order,
 * separators and their own error classification; no value is evaluated. */
void update_fingerprint_text(Sha256 &digest, std::string_view value);
void update_decimal_dimensions(Sha256 &digest,
                               std::span<const std::uint64_t> dimensions);
/** The four little-endian bytes of one binary32 value's bit pattern. */
[[nodiscard]] std::array<std::byte, 4U>
little_endian_binary32(float value) noexcept;
void update_binary32_values(Sha256 &digest, std::span<const float> values);

/** Appends one NUL-delimited parameter fingerprint entry (canonical name,
 * decimal dimensions, little-endian binary32 values). */
void update_parameter_fingerprint_entry(
    Sha256 &digest, std::string_view canonical_name,
    std::span<const std::uint64_t> dimensions, std::span<const float> values);

} // namespace kamerton::cryptography
