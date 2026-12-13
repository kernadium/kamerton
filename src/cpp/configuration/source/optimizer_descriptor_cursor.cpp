#include "optimizer_descriptor_cursor.hpp"

#include <cstddef>
#include <string>
#include <string_view>

#include "optimizer_descriptor_internal.hpp"

namespace kamerton::configuration::detail {
namespace {
constexpr std::string_view descriptor_error_prefix = "optimizer wire ";
} // namespace

OptimizerDescriptorCursor::OptimizerDescriptorCursor(
    std::span<const std::byte> bytes)
    : Base(bytes, descriptor_error_prefix) {}

std::string OptimizerDescriptorCursor::read_sha256() {
  std::string value = read_quoted_sha256_characters();
  if (!descriptor_digest_is_valid(value)) {
    refuse("optimizer wire SHA-256 is not canonical");
  }
  return value;
}

std::span<const std::byte>
OptimizerDescriptorCursor::read_flat_object(std::size_t maximum_byte_count) {
  const auto start = position();
  expect("{");
  bool quoted = false;
  while (position() - start < maximum_byte_count) {
    const char character = take();
    if (character == '\\') {
      refuse("optimizer compatibility strings must use plain ASCII");
    }
    if (character == '"') {
      quoted = !quoted;
    }
    if (!quoted && character == '{') {
      refuse("optimizer compatibility record must be flat");
    }
    if (!quoted && character == '}') {
      return bytes_since(start);
    }
  }
  refuse("optimizer compatibility record exceeds its exact bound");
}

void OptimizerDescriptorCursor::refuse(std::string_view message) {
  throw ConfigurationError(std::string(message));
}

} // namespace kamerton::configuration::detail
