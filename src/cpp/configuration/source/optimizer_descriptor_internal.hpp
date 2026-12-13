#pragma once

#include <string_view>

namespace kamerton::configuration::detail {
[[nodiscard]] bool descriptor_digest_is_valid(std::string_view value) noexcept;
} // namespace kamerton::configuration::detail
