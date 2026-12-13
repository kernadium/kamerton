#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace kamerton::configuration::detail {

/** Fixed ASCII/decimal mechanics; final adapters retain schema and error types.
 */
template <typename Failure> class FixedAsciiJsonCursor {
public:
  void expect(std::string_view expected) {
    for (const char character : expected) {
      if (take() != character) {
        refuse("grammar changed");
      }
    }
  }

  [[nodiscard]] std::string read_ascii_string() {
    expect("\"");
    std::string value;
    while (!next_is('"')) {
      const char character = take();
      if (character < 0x20 || character > 0x7e || character == '\\') {
        refuse("string is not plain ASCII");
      }
      value.push_back(character);
    }
    expect("\"");
    return value;
  }

  [[nodiscard]] std::uint64_t read_quoted_u64(std::uint64_t maximum,
                                              bool positive) {
    expect("\"");
    return read_decimal(maximum, '"', positive);
  }

  [[nodiscard]] std::uint32_t read_u32(std::uint32_t maximum) {
    const std::uint64_t value = read_decimal(maximum, '\0', true);
    return static_cast<std::uint32_t>(value);
  }

  [[nodiscard]] bool next_is(char expected) const noexcept {
    return offset_ < bytes_.size() &&
           std::to_integer<unsigned char>(bytes_[offset_]) ==
               static_cast<unsigned char>(expected);
  }

  void finish() const {
    if (offset_ != bytes_.size()) {
      refuse("payload has trailing bytes");
    }
  }

protected:
  // Final adapters pass only namespace-static constexpr diagnostic prefixes.
  FixedAsciiJsonCursor(std::span<const std::byte> bytes,
                       std::string_view diagnostic_prefix)
      : bytes_(bytes), diagnostic_prefix_(diagnostic_prefix) {
    if (bytes_.empty()) {
      refuse("payload is empty");
    }
  }

  [[nodiscard]] std::string read_quoted_sha256_characters() {
    expect("\"");
    std::string value;
    value.reserve(64U);
    for (std::size_t index = 0U; index < 64U; ++index) {
      value.push_back(take());
    }
    expect("\"");
    return value;
  }

  [[nodiscard]] char take() {
    if (offset_ == bytes_.size()) {
      refuse("payload is truncated");
    }
    return static_cast<char>(std::to_integer<unsigned char>(bytes_[offset_++]));
  }

  // A derived reader that returns raw bytes records the read position and later
  // takes the bytes read since then; the members themselves stay private.
  [[nodiscard]] std::size_t position() const noexcept { return offset_; }

  [[nodiscard]] std::span<const std::byte>
  bytes_since(std::size_t start) const {
    return bytes_.subspan(start, offset_ - start);
  }

private:
  enum class DecimalProgress : std::uint8_t { digit, terminator, delimiter };

  [[noreturn]] void refuse(std::string_view suffix) const {
    std::string message;
    message.reserve(diagnostic_prefix_.size() + suffix.size());
    message.append(diagnostic_prefix_);
    message.append(suffix);
    throw Failure(message);
  }

  [[nodiscard]] std::uint64_t read_decimal(std::uint64_t maximum,
                                           char terminator, bool positive) {
    std::uint64_t value = 0U;
    std::size_t digits = 0U;
    bool leading_zero = false;
    bool terminated = false;
    while (offset_ < bytes_.size()) {
      const DecimalProgress progress = consume_decimal_character(
          maximum, terminator, value, digits, leading_zero);
      if (progress == DecimalProgress::terminator) {
        terminated = true;
        break;
      }
      if (progress == DecimalProgress::delimiter) {
        break;
      }
    }
    validate_decimal_result(value, digits, terminator, terminated, positive,
                            maximum);
    return value;
  }

  // Bound/delimiter precede the distinct mutable decimal progress roles.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  [[nodiscard]] DecimalProgress consume_decimal_character(std::uint64_t maximum,
                                                          char terminator,
                                                          std::uint64_t &value,
                                                          std::size_t &digits,
                                                          bool &leading_zero) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    const char character =
        static_cast<char>(std::to_integer<unsigned char>(bytes_[offset_]));
    if (terminator != '\0' && character == terminator) {
      ++offset_;
      return DecimalProgress::terminator;
    }
    if (character < '0' || character > '9') {
      if (terminator != '\0') {
        refuse("decimal is malformed");
      }
      return DecimalProgress::delimiter;
    }
    append_decimal_digit(character, maximum, value, digits, leading_zero);
    ++offset_;
    return DecimalProgress::digit;
  }

  // Digit/bound precede value, count and leading-zero state as before.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  void append_decimal_digit(char character, std::uint64_t maximum,
                            std::uint64_t &value, std::size_t &digits,
                            bool &leading_zero) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    if (digits == 0U) {
      leading_zero = character == '0';
    } else if (leading_zero) {
      refuse("decimal has a leading zero");
    }
    const std::uint64_t digit = static_cast<std::uint64_t>(character - '0');
    if (digit > maximum || value > (maximum - digit) / 10U) {
      refuse("decimal exceeds its bound");
    }
    value = (value * 10U) + digit;
    ++digits;
  }

  void validate_decimal_result(std::uint64_t value, std::size_t digits,
                               char terminator, bool terminated, bool positive,
                               std::uint64_t maximum) const {
    if ((terminator != '\0' && !terminated) || digits == 0U ||
        (positive && value == 0U) || value > maximum) {
      refuse("decimal is outside its bound");
    }
  }

  std::span<const std::byte> bytes_;
  std::size_t offset_ = 0U;
  std::string_view diagnostic_prefix_;
};

} // namespace kamerton::configuration::detail
