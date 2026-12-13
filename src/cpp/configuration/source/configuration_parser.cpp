#include "configuration_internal.hpp"

#include <optional>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::configuration::detail {
namespace {

// Admitted documents need at most three nested containers. Retain generous
// syntactic headroom for values rejected by validation while bounding
// recursion.
constexpr std::size_t maximum_json_nesting_depth = 64U;

[[noreturn]] void throw_invalid_utf8() {
  throw ConfigurationError("configuration must be strict UTF-8 JSON");
}

[[nodiscard]] unsigned char required_utf8_byte(std::string_view value,
                                               std::size_t index) {
  if (index >= value.size()) {
    throw_invalid_utf8();
  }
  return static_cast<unsigned char>(value[index]);
}

struct MultibyteUtf8Lead final {
  std::size_t byte_count;
  unsigned char first_mask;
};

[[nodiscard]] DecodedUtf8Character
decode_multibyte_utf8(std::string_view value, std::size_t index,
                      unsigned char first, MultibyteUtf8Lead lead) {
  std::uint32_t code_point =
      static_cast<std::uint32_t>(first & lead.first_mask);
  unsigned char minimum = 0x80U;
  if (first == 0xe0U) {
    minimum = 0xa0U;
  } else if (first == 0xf0U) {
    minimum = 0x90U;
  }
  unsigned char maximum = 0xbfU;
  if (first == 0xedU) {
    maximum = 0x9fU;
  } else if (first == 0xf4U) {
    maximum = 0x8fU;
  }
  for (std::size_t offset = 1U; offset < lead.byte_count; ++offset) {
    const unsigned char continuation =
        required_utf8_byte(value, index + offset);
    if (continuation < minimum || continuation > maximum) {
      throw_invalid_utf8();
    }
    code_point =
        (code_point << 6U) | static_cast<std::uint32_t>(continuation & 0x3fU);
    minimum = 0x80U;
    maximum = 0xbfU;
  }
  return DecodedUtf8Character{
      .code_point = code_point,
      .byte_count = lead.byte_count,
  };
}

[[nodiscard]] std::size_t enter_container(std::size_t nesting_depth) {
  if (nesting_depth >= maximum_json_nesting_depth) {
    throw ConfigurationError(
        "configuration JSON nesting exceeds the supported depth");
  }
  return nesting_depth + 1U;
}

struct ConfigurationJsonCursorPolicy final {
  [[noreturn]] static void syntax_error() {
    throw ConfigurationError(
        "configuration fields or syntax are not canonical");
  }

  [[noreturn]] static void string_error(std::string_view suffix) {
    throw ConfigurationError("configuration" + std::string(suffix));
  }

  [[noreturn]] static void number_error(std::string_view suffix) {
    throw ConfigurationError("configuration number " + std::string(suffix));
  }
};

// One bounded canonical cursor owns scalar grammar, UTF-8 and UTF-16 key
// ordering without exposing intermediate parser state to detached helpers.
// source-exception: rules=SOURCE_CLASS_SIZE; reason=One cursor; owner=CPP
class CanonicalJsonParser final {
public:
  explicit CanonicalJsonParser(std::span<const std::byte> bytes)
      : cursor_(bytes) {
    detail::validate_strict_utf8(cursor_.text());
  }

  [[nodiscard]] JsonValue parse_document() {
    std::vector<Container> containers;
    std::optional<JsonValue> completed;
    while (true) {
      if (!completed.has_value()) {
        completed = begin_value(containers);
        if (!completed.has_value()) {
          continue;
        }
      }
      if (containers.empty()) {
        if (!cursor_.finished()) {
          throw ConfigurationError("configuration has trailing bytes");
        }
        return std::move(completed).value();
      }
      auto &parent = containers.back();
      append_child(parent, std::move(completed).value());
      completed.reset();
      if (cursor_.try_consume(parent.closing_character)) {
        completed = std::move(parent.value);
        containers.pop_back();
      } else {
        cursor_.expect(",");
        if (parent.closing_character == '}') {
          read_key(parent);
        }
      }
    }
  }

private:
  struct Container final {
    JsonValue value;
    char closing_character;
    std::string pending_key;
    std::vector<std::uint16_t> previous_key;
  };

  void read_key(Container &container) {
    if (!cursor_.at('"')) {
      throw ConfigurationError("configuration object key must be a string");
    }
    auto key = parse_string();
    auto order = detail::utf16_code_units(key);
    const auto &object = std::get<JsonObject>(container.value.storage);
    if (!object.names.empty() && order <= container.previous_key) {
      throw ConfigurationError(
          "configuration object keys must be unique and canonical");
    }
    container.pending_key = std::move(key);
    container.previous_key = std::move(order);
    cursor_.expect(":");
  }

  static void append_child(Container &container, JsonValue child) {
    if (auto *array = std::get_if<JsonValue::Array>(&container.value.storage)) {
      array->push_back(std::move(child));
    } else {
      auto &object = std::get<JsonObject>(container.value.storage);
      object.names.push_back(std::move(container.pending_key));
      object.values.push_back(std::move(child));
    }
  }

  [[nodiscard]] std::optional<JsonValue>
  begin_value(std::vector<Container> &containers) {
    if (cursor_.at('[') || cursor_.at('{')) {
      static_cast<void>(enter_container(containers.size()));
      const bool object = cursor_.at('{');
      cursor_.advance();
      Container container{
          .value = object ? JsonValue{.storage = JsonObject{}}
                          : JsonValue{.storage = JsonValue::Array{}},
          .closing_character = object ? '}' : ']',
          .pending_key = {},
          .previous_key = {},
      };
      if (cursor_.try_consume(container.closing_character)) {
        return std::move(container.value);
      }
      if (object) {
        read_key(container);
      }
      containers.push_back(std::move(container));
      return std::nullopt;
    }
    return parse_scalar();
  }

  [[nodiscard]] JsonValue parse_scalar() {
    if (auto literal = cursor_.try_consume_literal()) {
      return *std::move(literal);
    }
    if (cursor_.at('"')) {
      return JsonValue{.storage = parse_string()};
    }
    if (cursor_.at('-') || cursor_.current_is_digit()) {
      return JsonValue{.storage = parse_number()};
    }
    throw ConfigurationError("configuration contains invalid JSON syntax");
  }

  [[nodiscard]] std::string parse_string() {
    return cursor_.parse_string([this](char escaped, std::string &result) {
      if (try_append_common_json_escape(escaped, result)) {
        return;
      }
      if (escaped == 'u') {
        consume_unicode_control_escape(result);
        return;
      }
      throw ConfigurationError(
          "configuration string escape is not RFC 8785 canonical");
    });
  }

  void consume_unicode_control_escape(std::string &result) {
    const std::string_view remaining = cursor_.remaining();
    if (remaining.size() < 4U || remaining[0U] != '0' || remaining[1U] != '0') {
      throw ConfigurationError(
          "configuration string escape is not RFC 8785 canonical");
    }
    const unsigned int high = lowercase_hex_value(remaining[2U]);
    const unsigned int low = lowercase_hex_value(remaining[3U]);
    const unsigned int code = (high << 4U) | low;
    if (high > 15U || low > 15U || code > 0x1fU || code == 0x08U ||
        code == 0x09U || code == 0x0aU || code == 0x0cU || code == 0x0dU) {
      throw ConfigurationError(
          "configuration string escape is not RFC 8785 canonical");
    }
    cursor_.advance(4U);
    result.push_back(static_cast<char>(code));
  }

  [[nodiscard]] JsonNumber parse_number() {
    const std::string_view lexeme = cursor_.number_lexeme();
    validate_safe_json_integer_lexeme(lexeme, [] {
      throw ConfigurationError(
          "configuration integer number exceeds the JSON safe range");
    });
    const double value = parse_finite_json_binary64(lexeme, [] {
      throw ConfigurationError(
          "configuration number must be exact finite binary64");
    });
    if (format_canonical_number(value) != lexeme) {
      throw ConfigurationError(
          "configuration number is not RFC 8785 canonical");
    }
    return JsonNumber{.lexeme = std::string(lexeme), .value = value};
  }

  JsonTextCursor<ConfigurationJsonCursorPolicy> cursor_;
};

void require_current_contract(const JsonValue &document) {
  const auto *object = std::get_if<JsonValue::Object>(&document.storage);
  if (object == nullptr) {
    throw ConfigurationError("configuration must be one JSON object");
  }
  for (std::size_t index = 0U; index < object->names.size(); ++index) {
    if (object->names[index] != "contract_id") {
      continue;
    }
    const auto *contract_id =
        std::get_if<std::string>(&object->values[index].storage);
    if (contract_id == nullptr) {
      throw ConfigurationError(
          "configuration contract_id must be an exact string");
    }
    if (*contract_id != AdmittedConfiguration::contract_id) {
      throw ConfigurationError("configuration contract_id is unsupported");
    }
    return;
  }
  throw ConfigurationError("configuration contract_id is missing");
}

} // namespace

DecodedUtf8Character decode_utf8_character(std::string_view value,
                                           std::size_t index) {
  const unsigned char first = required_utf8_byte(value, index);
  if (first <= 0x7fU) {
    return DecodedUtf8Character{.code_point = first, .byte_count = 1U};
  }
  if (first >= 0xc2U && first <= 0xdfU) {
    return decode_multibyte_utf8(value, index, first,
                                 {
                                     .byte_count = 2U,
                                     .first_mask = 0x1fU,
                                 });
  }
  if (first >= 0xe0U && first <= 0xefU) {
    return decode_multibyte_utf8(value, index, first,
                                 {
                                     .byte_count = 3U,
                                     .first_mask = 0x0fU,
                                 });
  }
  if (first >= 0xf0U && first <= 0xf4U) {
    return decode_multibyte_utf8(value, index, first,
                                 {
                                     .byte_count = 4U,
                                     .first_mask = 0x07U,
                                 });
  }
  throw_invalid_utf8();
}

void validate_strict_utf8(std::string_view value) {
  if (value.starts_with("\xef\xbb\xbf")) {
    throw ConfigurationError("configuration must not have a UTF-8 BOM");
  }
  for (std::size_t index = 0U; index < value.size();) {
    index += decode_utf8_character(value, index).byte_count;
  }
}

std::vector<std::uint16_t> utf16_code_units(std::string_view value) {
  std::vector<std::uint16_t> result;
  for (std::size_t index = 0U; index < value.size();) {
    const DecodedUtf8Character decoded = decode_utf8_character(value, index);
    index += decoded.byte_count;
    if (decoded.code_point <= 0xffffU) {
      result.push_back(static_cast<std::uint16_t>(decoded.code_point));
    } else {
      const std::uint32_t supplementary = decoded.code_point - 0x1'0000U;
      result.push_back(
          static_cast<std::uint16_t>(0xd800U + (supplementary >> 10U)));
      result.push_back(
          static_cast<std::uint16_t>(0xdc00U + (supplementary & 0x03ffU)));
    }
  }
  return result;
}

JsonValue parse_configuration_document(std::span<const std::byte> bytes) {
  JsonValue document = parse_canonical_document(bytes);
  require_current_contract(document);
  return document;
}

JsonValue parse_canonical_document(std::span<const std::byte> bytes) {
  return CanonicalJsonParser(bytes).parse_document();
}

} // namespace kamerton::configuration::detail
