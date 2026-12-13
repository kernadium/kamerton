#pragma once

#include <filesystem>
#include <string>

#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

[[nodiscard]] std::string render_report(const RoofProbeEvidence &evidence);
void write_report_atomically(const std::filesystem::path &path,
                             const RoofProbeEvidence &evidence);

} // namespace kamerton::cpu_roof_probe
