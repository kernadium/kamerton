#pragma once

#include "kamerton/dtypes/finite_validation.hpp"

namespace kamerton::kokkos::data_type {

using kamerton::dtypes::BFloat16Bits;
using kamerton::dtypes::Binary32Bits;
using kamerton::dtypes::Binary64Bits;
using kamerton::dtypes::NonFiniteError;
using kamerton::dtypes::validate_finite;

} // namespace kamerton::kokkos::data_type
