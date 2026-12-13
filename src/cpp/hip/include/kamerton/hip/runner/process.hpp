#pragma once

#include <span>
#include <string_view>

#include "kamerton/hip/engine/materialization_capacity.hpp"

namespace kamerton::hip::runner {

/** Ordinary command arguments excluding the executable name; stdout stays
 * empty. */
[[nodiscard]] int run_process(
    std::span<const std::string_view> arguments,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit =
        engine::capacity::query_host_materialization_limit());

} // namespace kamerton::hip::runner
