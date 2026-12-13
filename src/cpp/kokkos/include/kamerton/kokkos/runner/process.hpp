#pragma once

#include <span>
#include <string_view>

namespace kamerton::kokkos::runner {

/** Ordinary verb --request PATH --report PATH executable lifecycle. */
[[nodiscard]] int run_process(std::string_view executable,
                              std::span<const std::string_view> arguments);

} // namespace kamerton::kokkos::runner
