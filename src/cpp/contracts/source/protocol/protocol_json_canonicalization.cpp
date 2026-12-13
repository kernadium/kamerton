#include "kamerton/contracts/protocol/json.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace kamerton::contracts::protocol::detail {
namespace {

/** One array or object being written: the next member position and, for an
 * object, its members in RFC 8785 order of their names' UTF-16 code units. */
struct OpenContainer final {
  const JsonValue::Array *array;
  const JsonObject *object;
  std::vector<std::size_t> member_order;
  std::size_t position;
};

[[nodiscard]] std::vector<std::size_t>
canonical_member_order(const JsonObject &object) {
  std::vector<std::size_t> order(object.names.size());
  for (std::size_t index = 0U; index < order.size(); ++index) {
    order[index] = index;
  }
  std::ranges::sort(order, {}, [&](std::size_t index) {
    return configuration::detail::utf16_code_units(object.names[index]);
  });
  return order;
}

void append_scalar(std::string &target, const JsonValue &value) {
  if (std::holds_alternative<std::nullptr_t>(value.storage)) {
    target += "null";
  } else if (const auto *flag = std::get_if<bool>(&value.storage)) {
    target += *flag ? "true" : "false";
  } else if (const auto *number = std::get_if<JsonNumber>(&value.storage)) {
    target += configuration::detail::format_canonical_number(number->value);
  } else {
    configuration::detail::append_escaped_json_string(
        target, std::get<std::string>(value.storage));
  }
}

/** Writes a scalar completely, or an array's or object's opening bracket and
 * returns the container for the caller's explicit stack (no recursion, so the
 * call depth does not grow with nesting). */
[[nodiscard]] std::optional<OpenContainer> begin_value(std::string &target,
                                                       const JsonValue &value) {
  if (const auto *array = std::get_if<JsonValue::Array>(&value.storage)) {
    target.push_back('[');
    return OpenContainer{
        .array = array,
        .object = nullptr,
        .member_order = {},
        .position = 0U,
    };
  }
  if (const auto *object = std::get_if<JsonObject>(&value.storage)) {
    auto order = canonical_member_order(*object);
    target.push_back('{');
    return OpenContainer{
        .array = nullptr,
        .object = object,
        .member_order = std::move(order),
        .position = 0U,
    };
  }
  append_scalar(target, value);
  return std::nullopt;
}

/** Writes the innermost container's closing bracket when every member is
 * written; otherwise its separator, an object member's name and colon, and
 * the start of the next member value. */
void advance(std::string &target, std::vector<OpenContainer> &open) {
  auto &container = open.back();
  const std::size_t member_count = container.array != nullptr
                                       ? container.array->size()
                                       : container.member_order.size();
  if (container.position == member_count) {
    target.push_back(container.array != nullptr ? ']' : '}');
    open.pop_back();
    return;
  }
  if (container.position != 0U) {
    target.push_back(',');
  }
  const JsonValue *member = nullptr;
  if (container.array != nullptr) {
    member = &(*container.array)[container.position];
  } else {
    const std::size_t index = container.member_order[container.position];
    configuration::detail::append_escaped_json_string(
        target, container.object->names[index]);
    target.push_back(':');
    member = &container.object->values[index];
  }
  ++container.position;
  if (auto nested = begin_value(target, *member)) {
    open.push_back(std::move(nested).value());
  }
}

} // namespace

std::vector<std::byte> canonicalize_protocol_json(const JsonValue &value) {
  std::string text;
  std::vector<OpenContainer> open;
  if (auto container = begin_value(text, value)) {
    open.push_back(std::move(container).value());
  }
  while (!open.empty()) {
    advance(text, open);
  }
  const auto bytes = std::as_bytes(std::span{text});
  return {bytes.begin(), bytes.end()};
}

} // namespace kamerton::contracts::protocol::detail
