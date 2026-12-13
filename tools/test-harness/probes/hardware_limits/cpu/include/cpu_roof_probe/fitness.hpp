#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "cpu_roof_probe/linux_text.hpp"
#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

[[nodiscard]] FitnessEvidence
collect_sustained_fitness_preflight(const ProbeSettings &settings);
void collect_fitness_postflight(FitnessEvidence &evidence);
[[nodiscard]] bool fitness_sample_passes_preflight(const FitnessSample &sample);
[[nodiscard]] bool cpu_busy_window_is_idle(const FitnessSample &earlier,
                                           const FitnessSample &later);
[[nodiscard]] bool swap_paging_window_is_quiet(const FitnessSample &baseline,
                                               const FitnessSample &later);
[[nodiscard]] std::string
format_preflight_failure_message(std::uint32_t sample_index,
                                 const FitnessSample &sample,
                                 const FitnessSample *previous = nullptr,
                                 const FitnessSample *baseline = nullptr);

} // namespace kamerton::cpu_roof_probe
