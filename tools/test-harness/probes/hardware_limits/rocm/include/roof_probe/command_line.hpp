#pragma once

#include <optional>

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

[[nodiscard]] std::optional<CommandLineOptions>
parse_command_line(int argument_count, const char *const *argument_values);

} // namespace kamerton::roof_probe
