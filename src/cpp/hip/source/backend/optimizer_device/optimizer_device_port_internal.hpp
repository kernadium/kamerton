#pragma once

#include <cstdint>
#include <vector>

#include "optimizer_device_port.hpp"
#include "optimizer_device_program_launch.hpp"

// Helpers shared by optimizer_device_port.cpp and optimizer_device_program.cpp.
// The inline namespace keeps unqualified lookup inside backend unchanged.

namespace kamerton::hip::backend::inline optimizer_device_port_internal {

namespace port = optimizer::device_port;
using port::DevicePortError;
using port::DevicePortErrorCode;
using port::StorageElement;

[[nodiscard]] std::vector<port::ViewShape>
declared_outputs(const port::ProgramRequest &request);
[[nodiscard]] detail::OptimizerProgramScalars
forwarded_scalars(const port::ProgramScalars &scalars,
                  std::uint64_t cohort_count);

} // namespace kamerton::hip::backend::inline optimizer_device_port_internal
