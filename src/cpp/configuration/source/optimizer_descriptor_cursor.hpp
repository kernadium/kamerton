#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/detail/fixed_ascii_json_cursor.hpp"

namespace kamerton::configuration::detail {

/** Exact bounded ASCII cursor for fixed optimizer descriptor JSON grammars. */
class OptimizerDescriptorCursor final
    : private FixedAsciiJsonCursor<ConfigurationError> {
  using Base = FixedAsciiJsonCursor<ConfigurationError>;

public:
  explicit OptimizerDescriptorCursor(std::span<const std::byte> bytes);

  using Base::expect;
  using Base::finish;
  using Base::next_is;
  using Base::read_ascii_string;
  using Base::read_quoted_u64;
  using Base::read_u32;
  [[nodiscard]] std::string read_sha256();
  [[nodiscard]] std::span<const std::byte>
  read_flat_object(std::size_t maximum_byte_count);

private:
  [[noreturn]] static void refuse(std::string_view message);
};

} // namespace kamerton::configuration::detail
