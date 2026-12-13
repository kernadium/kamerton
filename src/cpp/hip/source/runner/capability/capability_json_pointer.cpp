#include "capability_route.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace kamerton::hip::runner::detail {
namespace {

[[nodiscard]] std::optional<std::string>
unescape_pointer_token(std::string_view token) {
  std::string result;
  for (std::size_t index = 0U; index < token.size(); ++index) {
    if (token[index] != '~') {
      result.push_back(token[index]);
      continue;
    }
    if (index + 1U == token.size() ||
        (token[index + 1U] != '0' && token[index + 1U] != '1')) {
      return std::nullopt;
    }
    result.push_back(token[index + 1U] == '0' ? '~' : '/');
    ++index;
  }
  return result;
}

[[nodiscard]] const JsonValue *pointer_step(const JsonValue &value,
                                            const std::string &token) {
  if (const auto *object = std::get_if<JsonObject>(&value.storage)) {
    const auto name = std::ranges::find(object->names, token);
    if (name == object->names.end()) {
      return nullptr;
    }
    return &object->values.at(static_cast<std::size_t>(
        std::ranges::distance(object->names.begin(), name)));
  }
  const auto *array = std::get_if<JsonValue::Array>(&value.storage);
  const bool canonical_index =
      !token.empty() &&
      std::ranges::all_of(token,
                          [](char character) {
                            return character >= '0' && character <= '9';
                          }) &&
      (token == "0" || token.front() != '0');
  if (array == nullptr || !canonical_index || token.size() > 18U) {
    return nullptr;
  }
  const auto index = static_cast<std::size_t>(std::stoull(token));
  return index < array->size() ? &array->at(index) : nullptr;
}

} // namespace

const JsonValue *resolve_json_pointer(const JsonValue &document,
                                      std::string_view pointer) {
  if (pointer.empty()) {
    return &document;
  }
  if (pointer.front() != '/') {
    return nullptr;
  }
  const JsonValue *current = &document;
  std::size_t position = 1U;
  for (;;) {
    const std::size_t end = pointer.find('/', position);
    const auto token = unescape_pointer_token(pointer.substr(
        position, end == std::string_view::npos ? std::string_view::npos
                                                : end - position));
    current = token.has_value() ? pointer_step(*current, *token) : nullptr;
    if (current == nullptr || end == std::string_view::npos) {
      return current;
    }
    position = end + 1U;
  }
}

} // namespace kamerton::hip::runner::detail
