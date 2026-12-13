#pragma once

#include "kamerton/runner/runner_error.hpp"

namespace kamerton::kokkos::runner {

// The C++ family runner owns the one runner error type.
using ::kamerton::runner::identifier;
using ::kamerton::runner::RunnerError;
using ::kamerton::runner::RunnerErrorCode;

} // namespace kamerton::kokkos::runner
