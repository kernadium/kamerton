#pragma once

#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

void prepare_evidence_store(const ProbeSettings &settings);
[[nodiscard]] FileIdentity
retain_file_in_evidence_store(const ProbeSettings &settings,
                              const FileIdentity &source);
void require_unchanged_origin_receipts(const ExecutionBinding &binding);

} // namespace kamerton::cpu_roof_probe
