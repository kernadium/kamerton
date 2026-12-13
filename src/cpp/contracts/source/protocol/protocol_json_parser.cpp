#include "kamerton/contracts/protocol/json.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "protocol_json_parser_internal.hpp"

namespace kamerton::contracts::protocol::detail {
namespace {

[[noreturn]] void format_error(std::string_view message) {
  throw ProtocolError(ProtocolErrorCode::invalid_json_format, message);
}

struct ProtocolJsonCursorPolicy final {
  [[noreturn]] static void syntax_error() {
    format_error("request fields or syntax are not valid JSON");
  }

  [[noreturn]] static void string_error(std::string_view suffix) {
    format_error("request" + std::string(suffix));
  }

  [[noreturn]] static void number_error(std::string_view suffix) {
    format_error("request JSON number " + std::string(suffix));
  }
};

void append_utf8(std::string &target, std::uint32_t code_point) {
  if (code_point <= 0x7fU) {
    target.push_back(static_cast<char>(code_point));
  } else if (code_point <= 0x7ffU) {
    target.push_back(static_cast<char>(0xc0U | (code_point >> 6U)));
    target.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
  } else if (code_point <= 0xffffU) {
    target.push_back(static_cast<char>(0xe0U | (code_point >> 12U)));
    target.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3fU)));
    target.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
  } else {
    target.push_back(static_cast<char>(0xf0U | (code_point >> 18U)));
    target.push_back(static_cast<char>(0x80U | ((code_point >> 12U) & 0x3fU)));
    target.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3fU)));
    target.push_back(static_cast<char>(0x80U | (code_point & 0x3fU)));
  }
}

/**
 * One strict pass over protocol JSON. Containers are parsed with an explicit
 * stack of open containers instead of recursion, so the call depth is fixed
 * and the 64-container bound is the only nesting limit. Every check runs at
 * the same byte and in the same order as a left-to-right recursive descent:
 * the depth check before an opening bracket is consumed, whitespace after it,
 * then the empty-container close, each object key (string, unique after
 * decoding, then the colon) before its value, and the separator or the close
 * after each value.
 */
// One bounded protocol cursor preserves decoded-key uniqueness and byte-ordered
// refusals across scalar and container grammar without exposing cursor state.
// One cursor; owner=CPP
class ProtocolJsonParser final {
public:
  ProtocolJsonParser(std::span<const std::byte> bytes, JsonDocumentKind kind);
  [[nodiscard]] JsonValue parse_document();

private:
  /** An array or object whose members are still being read. */
  struct OpenContainer final {
    JsonValue value;
    char closing_character;
    std::set<std::string, std::less<>> decoded_names;
  };

  /** A scalar value, or nothing when the value opened a container that is now
   * the innermost open container. */
  [[nodiscard]] std::optional<JsonValue>
  parse_value_or_open(std::vector<OpenContainer> &open) {
    cursor_.skip_ascii_whitespace();
    if (auto literal = cursor_.try_consume_literal()) {
      return literal;
    }
    if (cursor_.at('"')) {
      return JsonValue{.storage = parse_string()};
    }
    if (cursor_.at('[') || cursor_.at('{')) {
      require_nesting_below_limit(open.size());
      const bool object = cursor_.at('{');
      cursor_.expect(object ? "{" : "[");
      cursor_.skip_ascii_whitespace();
      open.push_back({
          .value = object ? JsonValue{.storage = JsonValue::Object{}}
                          : JsonValue{.storage = JsonValue::Array{}},
          .closing_character = object ? '}' : ']',
          .decoded_names = {},
      });
      return std::nullopt;
    }
    if (cursor_.at('-') || cursor_.current_is_digit()) {
      if (is_strict_fixture_receipt_hash(open, kind_)) {
        return JsonValue{
            .storage =
                parse_strict_fixture_receipt_hash(cursor_.number_lexeme()),
        };
      }
      return JsonValue{.storage = parse_number()};
    }
    format_error("request contains invalid JSON syntax");
  }

  /** Reads one member name and its colon; the name is recorded before its
   * value is parsed. */
  void read_member_name(OpenContainer &container) {
    if (!cursor_.at('"')) {
      format_error("request object key must be a string");
    }
    std::string key = parse_string();
    if (!container.decoded_names.insert(key).second) {
      format_error("request object keys must be unique after decoding");
    }
    cursor_.skip_ascii_whitespace();
    cursor_.expect(":");
    std::get<JsonValue::Object>(container.value.storage)
        .names.push_back(std::move(key));
  }

  static void append_member_value(OpenContainer &container, JsonValue value) {
    if (auto *array = std::get_if<JsonValue::Array>(&container.value.storage)) {
      array->push_back(std::move(value));
    } else {
      std::get<JsonValue::Object>(container.value.storage)
          .values.push_back(std::move(value));
    }
  }

  /** Closes the innermost container when its closing bracket is next and
   * returns its completed value. */
  [[nodiscard]] std::optional<JsonValue>
  close_if_at_end(std::vector<OpenContainer> &open) {
    if (!cursor_.try_consume(open.back().closing_character)) {
      return std::nullopt;
    }
    JsonValue completed = std::move(open.back().value);
    open.pop_back();
    return completed;
  }

  /** Starts the next member of the innermost container: an object reads its
   * name first; either kind then reads the member value. */
  [[nodiscard]] std::optional<JsonValue>
  begin_member(std::vector<OpenContainer> &open) {
    if (open.back().closing_character == '}') {
      read_member_name(open.back());
    }
    return parse_value_or_open(open);
  }

  /** Stores a completed member value in the innermost container, then reads
   * either its closing bracket or the separator and the next member. */
  [[nodiscard]] std::optional<JsonValue>
  continue_after_member(std::vector<OpenContainer> &open, JsonValue value) {
    append_member_value(open.back(), std::move(value));
    cursor_.skip_ascii_whitespace();
    if (auto completed = close_if_at_end(open)) {
      return completed;
    }
    cursor_.expect(",");
    if (open.back().closing_character == '}') {
      cursor_.skip_ascii_whitespace();
    }
    return begin_member(open);
  }

  [[nodiscard]] std::string parse_string() {
    return cursor_.parse_string([this](char escaped, std::string &result) {
      if (configuration::detail::try_append_common_json_escape(escaped,
                                                               result)) {
        return;
      }
      if (escaped == '/') {
        result.push_back('/');
        return;
      }
      if (escaped == 'u') {
        consume_unicode_escape(result);
        return;
      }
      format_error("request string contains an invalid escape");
    });
  }

  [[nodiscard]] std::uint16_t consume_code_unit() {
    const std::string_view remaining = cursor_.remaining();
    if (remaining.size() < 4U) {
      format_error("request string has a truncated Unicode escape");
    }
    std::uint16_t value = 0U;
    for (std::size_t digit = 0U; digit < 4U; ++digit) {
      const unsigned int part =
          configuration::detail::hexadecimal_value(remaining[digit]);
      if (part > 15U) {
        format_error("request string has an invalid Unicode escape");
      }
      value = static_cast<std::uint16_t>(
          (static_cast<std::uint32_t>(value) << 4U) | part);
    }
    cursor_.advance(4U);
    return value;
  }

  void consume_unicode_escape(std::string &result) {
    const std::uint16_t first = consume_code_unit();
    if (first >= 0xdc00U && first <= 0xdfffU) {
      format_error("request string contains a lone low surrogate");
    }
    if (first < 0xd800U || first > 0xdbffU) {
      append_utf8(result, first);
      return;
    }
    if (!cursor_.try_consume("\\u")) {
      format_error("request string has an incomplete surrogate pair");
    }
    const std::uint16_t second = consume_code_unit();
    if (second < 0xdc00U || second > 0xdfffU) {
      format_error("request string has an invalid surrogate pair");
    }
    const std::uint32_t code_point =
        0x1'0000U + ((static_cast<std::uint32_t>(first) - 0xd800U) << 10U) +
        (static_cast<std::uint32_t>(second) - 0xdc00U);
    append_utf8(result, code_point);
  }

  [[nodiscard]] JsonNumber parse_number() {
    const std::string_view lexeme = cursor_.number_lexeme();
    const double value =
        configuration::detail::parse_finite_json_binary64(lexeme, [] {
          format_error("request JSON number must be finite binary64");
        });
    configuration::detail::validate_safe_json_integer_lexeme(lexeme, [] {
      format_error("request integer exceeds the interoperable JSON range");
    });
    return JsonNumber{.lexeme = std::string(lexeme), .value = value};
  }

  configuration::detail::JsonTextCursor<ProtocolJsonCursorPolicy> cursor_;
  JsonDocumentKind kind_;
};

ProtocolJsonParser::ProtocolJsonParser(std::span<const std::byte> bytes,
                                       JsonDocumentKind kind)
    : cursor_(bytes), kind_(kind) {
  if (cursor_.text().starts_with("\xef\xbb\xbf")) {
    format_error("request JSON must not have a UTF-8 byte-order mark");
  }
  try {
    configuration::detail::validate_strict_utf8(cursor_.text());
  } catch (const configuration::ConfigurationError &) {
    format_error("request must be strict UTF-8 JSON");
  }
}

JsonValue ProtocolJsonParser::parse_document() {
  cursor_.skip_ascii_whitespace();
  std::vector<OpenContainer> open;
  std::optional<JsonValue> completed = parse_value_or_open(open);
  // Until the outermost value completes: a completed value is a member of the
  // innermost open container; no completed value means that container was
  // just opened and either closes empty or begins its first member.
  while (!completed.has_value() || !open.empty()) {
    if (completed.has_value()) {
      JsonValue member = *std::move(completed);
      completed = continue_after_member(open, std::move(member));
    } else if (auto closed = close_if_at_end(open)) {
      completed = std::move(closed);
    } else {
      completed = begin_member(open);
    }
  }
  cursor_.skip_ascii_whitespace();
  if (!cursor_.finished()) {
    format_error("request JSON contains trailing bytes");
  }
  return *std::move(completed);
}

} // namespace

JsonValue parse_protocol_json(std::span<const std::byte> bytes) {
  return ProtocolJsonParser(bytes, JsonDocumentKind::protocol).parse_document();
}

JsonValue parse_strict_math_fixture_json(std::span<const std::byte> bytes) {
  return ProtocolJsonParser(bytes, JsonDocumentKind::strict_math_fixture)
      .parse_document();
}

} // namespace kamerton::contracts::protocol::detail
