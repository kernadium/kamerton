#pragma once

#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::kokkos::data_type {

using kamerton::dtypes::BFloat16;

template <typename Element>
using TensorView = kamerton::dtypes::TensorView<Element>;

template <typename Element>
using OwnedTensor = kamerton::dtypes::OwnedTensor<Element>;

} // namespace kamerton::kokkos::data_type
