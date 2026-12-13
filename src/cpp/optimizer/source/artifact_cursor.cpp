#include "kamerton/optimizer/representation/artifact_cursor.hpp"

#include <cstddef>
#include <string>
#include <string_view>

#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::optimizer::representation {
namespace {
constexpr std::string_view artifact_error_prefix = "artifact JSON ";
} // namespace

ArtifactCursor::ArtifactCursor(std::span<const std::byte> bytes)
    : Base(bytes, artifact_error_prefix) {}

std::string ArtifactCursor::read_sha256() {
  std::string value = read_quoted_sha256_characters();
  if (!tensorpack::serialization::is_lowercase_sha256(value)) {
    throw ArtifactCursorError(
        std::string("artifact JSON SHA-256 is not canonical"));
  }
  return value;
}

} // namespace kamerton::optimizer::representation
