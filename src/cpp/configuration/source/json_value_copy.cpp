#include "kamerton/configuration/detail/json.hpp"

#include <type_traits>

namespace kamerton::configuration::detail {
namespace {
struct CopyFrame final {
  const JsonValue *source;
  JsonValue *destination;
};

void copy_children(const JsonValue::Array &source,
                   JsonValue::Array &destination,
                   std::vector<CopyFrame> &pending) {
  for (std::size_t index = 0U; index < source.size(); ++index) {
    pending.push_back(
        {.source = &source[index], .destination = &destination[index]});
  }
}

void copy_value(const CopyFrame &frame, std::vector<CopyFrame> &pending) {
  std::visit(
      [&](const auto &value) {
        using Value = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<Value, JsonValue::Array>) {
          frame.destination->storage = JsonValue::Array(value.size());
          copy_children(value,
                        std::get<JsonValue::Array>(frame.destination->storage),
                        pending);
        } else if constexpr (std::is_same_v<Value, JsonObject>) {
          frame.destination->storage = JsonObject{
              .names = value.names,
              .values = JsonValue::Array(value.values.size()),
          };
          copy_children(value.values,
                        std::get<JsonObject>(frame.destination->storage).values,
                        pending);
        } else {
          frame.destination->storage = value;
        }
      },
      frame.source->storage);
}
} // namespace

JsonValue clone_json_value(const JsonValue &source) {
  JsonValue result;
  // Child vectors are fully sized before their element addresses are queued,
  // and never resized afterwards: copying only assigns element storage. Source
  // nodes stay const, and result is not moved until every frame has been used.
  std::vector<CopyFrame> pending{{.source = &source, .destination = &result}};
  while (!pending.empty()) {
    const auto frame = pending.back();
    pending.pop_back();
    copy_value(frame, pending);
  }
  return result;
}

} // namespace kamerton::configuration::detail
