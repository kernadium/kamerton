#pragma once

#include <filesystem>
#include <string>

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

[[nodiscard]] std::string render_report(const RoofProbeEvidence &evidence);
void write_report_atomically(const std::filesystem::path &report_path,
                             const RoofProbeEvidence &evidence);

} // namespace kamerton::roof_probe
