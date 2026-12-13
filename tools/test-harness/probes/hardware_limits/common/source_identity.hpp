#pragma once

#include <string_view>

namespace kamerton::hardware_limits {
/** Actual configured build inputs; a development image cannot publish them. */
[[nodiscard]] std::string_view configured_source_identity();
} // namespace kamerton::hardware_limits
