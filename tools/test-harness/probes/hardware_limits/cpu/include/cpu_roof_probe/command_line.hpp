#pragma once

#include <optional>

#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

[[nodiscard]] std::optional<ProbeSettings>
parse_command_line(int argument_count, const char *const *argument_values);

} // namespace kamerton::cpu_roof_probe
