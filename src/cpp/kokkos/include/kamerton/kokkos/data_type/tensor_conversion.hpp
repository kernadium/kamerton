#pragma once

#include "kamerton/dtypes/tensor_conversion.hpp"
#include "kamerton/kokkos/data_type/scalar_conversion.hpp"
#include "kamerton/kokkos/data_type/tensor.hpp"

namespace kamerton::kokkos::data_type {

using kamerton::dtypes::TensorConversionRoute;

template <typename Element>
using TensorConversionResult =
    kamerton::dtypes::TensorConversionResult<Element>;

using kamerton::dtypes::convert_tensor;
using kamerton::dtypes::identifier;
using kamerton::dtypes::validate_finite;

} // namespace kamerton::kokkos::data_type
