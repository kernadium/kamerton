#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/configuration/configuration.hpp"

namespace kamerton::configuration::detail {

struct JsonValue;
[[nodiscard]] JsonValue
parse_canonical_document(std::span<const std::byte> bytes);

struct JsonNumber final {
  std::string lexeme;
  double value;
};

struct JsonValue;

struct JsonObject final {
  std::vector<std::string> names;
  std::vector<JsonValue> values;
};

struct JsonValue final {
  using Array = std::vector<JsonValue>;
  using Object = JsonObject;
  using Storage = std::variant<std::nullptr_t, bool, JsonNumber, std::string,
                               Array, Object>;

  Storage storage;
};

// Preserve owned JSON trees without recursively invoking their generated copy
// constructors. Parsing/admission limits remain with the original readers.
[[nodiscard]] JsonValue clone_json_value(const JsonValue &source);

struct DecodedUtf8Character final {
  std::uint32_t code_point;
  std::size_t byte_count;
};

[[nodiscard]] DecodedUtf8Character decode_utf8_character(std::string_view value,
                                                         std::size_t index);
void validate_strict_utf8(std::string_view value);
[[nodiscard]] std::vector<std::uint16_t>
utf16_code_units(std::string_view value);
[[nodiscard]] std::string format_canonical_number(double value);
void append_escaped_json_string(std::string &target, std::string_view value);
[[nodiscard]] std::string escaped_json_string(std::string_view value);

inline constexpr std::int64_t maximum_safe_json_integer =
    9'007'199'254'740'991LL;

[[nodiscard]] inline unsigned int lowercase_hex_value(char value) noexcept {
  if (value >= '0' && value <= '9') {
    return static_cast<unsigned int>(value - '0');
  }
  if (value >= 'a' && value <= 'f') {
    return static_cast<unsigned int>(value - 'a' + 10);
  }
  return 16U;
}

[[nodiscard]] inline unsigned int hexadecimal_value(char value) noexcept {
  if (value >= 'A' && value <= 'F') {
    return static_cast<unsigned int>(value - 'A' + 10);
  }
  return lowercase_hex_value(value);
}

[[nodiscard]] inline bool
try_append_common_json_escape(char escaped, std::string &result) noexcept {
  constexpr std::string_view escapes = "\"\\bfnrt";
  constexpr std::string_view values = "\"\\\b\f\n\r\t";
  const std::size_t position = escapes.find(escaped);
  if (position == std::string_view::npos) {
    return false;
  }
  result.push_back(values[position]);
  return true;
}

template <typename ErrorFactory>
inline void validate_safe_json_integer_lexeme(std::string_view lexeme,
                                              const ErrorFactory &on_error) {
  if (lexeme.find_first_of(".eE") == std::string_view::npos) {
    std::int64_t integer = 0;
    const auto [integer_end, integer_error] =
        std::from_chars(lexeme.begin(), lexeme.end(), integer);
    if (integer_error != std::errc{} || integer_end != lexeme.end() ||
        integer < -maximum_safe_json_integer ||
        integer > maximum_safe_json_integer) {
      on_error();
    }
  }
}

template <typename ErrorFactory>
[[nodiscard]] inline double
parse_finite_json_binary64(std::string_view lexeme,
                           const ErrorFactory &on_error) {
  double value = 0.0;
  const auto [end, error] = std::from_chars(lexeme.begin(), lexeme.end(), value,
                                            std::chars_format::general);
  if (error != std::errc{} || end != lexeme.end() || !std::isfinite(value)) {
    on_error();
  }
  return value;
}

template <typename ErrorPolicy> class JsonTextCursor final {
public:
  explicit JsonTextCursor(std::span<const std::byte> bytes)
      : text_(bytes.size(), '\0') {
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
      text_[index] =
          static_cast<char>(std::to_integer<unsigned char>(bytes[index]));
    }
  }

  [[nodiscard]] std::string_view text() const noexcept { return text_; }

  [[nodiscard]] std::string_view remaining() const noexcept {
    return std::string_view(text_).substr(offset_);
  }

  void advance(std::size_t count = 1U) noexcept { offset_ += count; }

  [[nodiscard]] bool starts_with(std::string_view value) const noexcept {
    return remaining().starts_with(value);
  }

  [[nodiscard]] bool at(char value) const noexcept {
    return offset_ < text_.size() && text_[offset_] == value;
  }

  [[nodiscard]] bool current_is_digit() const noexcept {
    return offset_ < text_.size() && text_[offset_] >= '0' &&
           text_[offset_] <= '9';
  }

  [[nodiscard]] bool finished() const noexcept {
    return offset_ == text_.size();
  }

  [[nodiscard]] bool try_consume(char expected) noexcept {
    if (!at(expected)) {
      return false;
    }
    ++offset_;
    return true;
  }

  [[nodiscard]] bool try_consume(std::string_view expected) noexcept {
    if (!starts_with(expected)) {
      return false;
    }
    offset_ += expected.size();
    return true;
  }

  void expect(std::string_view expected) {
    if (!try_consume(expected)) {
      ErrorPolicy::syntax_error();
    }
  }

  void skip_ascii_whitespace() noexcept {
    while (!finished() && (text_[offset_] == ' ' || text_[offset_] == '\t' ||
                           text_[offset_] == '\n' || text_[offset_] == '\r')) {
      ++offset_;
    }
  }

  [[nodiscard]] std::optional<JsonValue> try_consume_literal() noexcept {
    if (try_consume("null")) {
      return JsonValue{.storage = nullptr};
    }
    if (try_consume("true")) {
      return JsonValue{.storage = true};
    }
    if (try_consume("false")) {
      return JsonValue{.storage = false};
    }
    return std::nullopt;
  }

  template <typename EscapeConsumer>
  [[nodiscard]] std::string parse_string(const EscapeConsumer &consume_escape) {
    expect("\"");
    std::string result;
    while (!finished()) {
      const auto character = static_cast<unsigned char>(text_[offset_]);
      if (character == static_cast<unsigned char>('"')) {
        ++offset_;
        return result;
      }
      if (character == static_cast<unsigned char>('\\')) {
        ++offset_;
        if (finished()) {
          ErrorPolicy::string_error(" string has a truncated escape");
        }
        consume_escape(text_[offset_++], result);
      } else if (character < 0x20U) {
        ErrorPolicy::string_error(
            " string contains an unescaped control character");
      } else {
        const std::size_t character_size =
            decode_utf8_character(text_, offset_).byte_count;
        result.append(text_, offset_, character_size);
        offset_ += character_size;
      }
    }
    ErrorPolicy::string_error(" contains an unterminated string");
  }

  [[nodiscard]] std::string_view number_lexeme() {
    const std::size_t start = offset_;
    if (at('-')) {
      ++offset_;
    }
    if (finished()) {
      ErrorPolicy::number_error("is incomplete");
    }
    consume_integer_digits();
    consume_fraction_digits();
    consume_exponent_digits();
    return std::string_view(text_).substr(start, offset_ - start);
  }

private:
  void consume_integer_digits() {
    if (at('0')) {
      ++offset_;
      if (current_is_digit()) {
        ErrorPolicy::number_error("has a leading zero");
      }
      return;
    }
    if (!current_is_digit()) {
      ErrorPolicy::number_error("has invalid integer syntax");
    }
    consume_digits();
  }

  void consume_fraction_digits() {
    if (!at('.')) {
      return;
    }
    ++offset_;
    const std::size_t start = offset_;
    consume_digits();
    if (offset_ == start) {
      ErrorPolicy::number_error("has an empty fraction");
    }
  }

  void consume_exponent_digits() {
    if (!at('e') && !at('E')) {
      return;
    }
    ++offset_;
    if (at('+') || at('-')) {
      ++offset_;
    }
    const std::size_t start = offset_;
    consume_digits();
    if (offset_ == start) {
      ErrorPolicy::number_error("has an empty exponent");
    }
  }

  void consume_digits() noexcept {
    while (current_is_digit()) {
      ++offset_;
    }
  }

  std::string text_;
  std::size_t offset_ = 0U;
};

template <typename Target, typename ErrorFactory>
[[nodiscard]] inline const Target &
require_json_alternative(const JsonValue &value,
                         const ErrorFactory &make_error) {
  const auto *typed = std::get_if<Target>(&value.storage);
  if (typed == nullptr) {
    throw make_error();
  }
  return *typed;
}

template <typename ErrorFactory>
[[nodiscard]] inline const JsonValue &
require_json_field(const JsonObject &object, std::string_view field,
                   const ErrorFactory &make_error) {
  for (std::size_t index = 0U; index < object.names.size(); ++index) {
    if (object.names[index] == field) {
      return object.values[index];
    }
  }
  throw make_error();
}

template <typename ErrorFactory>
inline void
require_json_ordered_fields(const JsonObject &object,
                            std::span<const std::string_view> expected,
                            const ErrorFactory &make_error) {
  if (!std::ranges::equal(object.names, expected)) {
    throw make_error();
  }
}

template <typename SizeErrorFactory, typename UnknownFieldErrorFactory>
inline void
require_json_field_set(const JsonObject &object,
                       std::span<const std::string_view> expected,
                       const SizeErrorFactory &make_size_error,
                       const UnknownFieldErrorFactory &make_unknown_error) {
  if (object.names.size() != expected.size()) {
    throw make_size_error();
  }
  for (const std::string &name : object.names) {
    if (std::ranges::find(expected, std::string_view(name)) == expected.end()) {
      throw make_unknown_error(name);
    }
  }
}

} // namespace kamerton::configuration::detail

namespace kamerton::configuration::json_fields {

/** Append one named member to an ordered JSON object. */
inline void append(detail::JsonObject &object, std::string_view name,
                   detail::JsonValue value) {
  object.names.emplace_back(name);
  object.values.push_back(std::move(value));
}

/** Construct a JSON string value from an ASCII or UTF-8 string view. */
[[nodiscard]] inline detail::JsonValue text(std::string_view value) {
  return {.storage = std::string(value)};
}

} // namespace kamerton::configuration::json_fields
