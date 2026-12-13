#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

using hardware_limits::sha256_bytes;
using hardware_limits::sha256_file;
using hardware_limits::sha256_text;
[[nodiscard]] FileIdentity file_identity(const std::filesystem::path &path);

} // namespace kamerton::cpu_roof_probe
