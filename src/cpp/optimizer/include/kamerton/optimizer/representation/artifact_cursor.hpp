#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kamerton/configuration/detail/fixed_ascii_json_cursor.hpp"

namespace kamerton::optimizer::representation {

class ArtifactCursorError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/** Exact bounded ASCII cursor for fixed artifact-owned JSON grammars. */
class ArtifactCursor final
    : private configuration::detail::FixedAsciiJsonCursor<ArtifactCursorError> {
  using Base = configuration::detail::FixedAsciiJsonCursor<ArtifactCursorError>;

public:
  explicit ArtifactCursor(std::span<const std::byte> bytes);

  using Base::expect;
  using Base::finish;
  using Base::next_is;
  using Base::read_ascii_string;
  using Base::read_quoted_u64;
  using Base::read_u32;
  [[nodiscard]] std::string read_sha256();
};

} // namespace kamerton::optimizer::representation
