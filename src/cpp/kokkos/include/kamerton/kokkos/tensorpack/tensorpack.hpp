#pragma once

#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::tensorpack {

using ::kamerton::tensorpack::hash_tensor_pack;
using ::kamerton::tensorpack::read_tensor_pack;
using ::kamerton::tensorpack::ResourceBudget;
using ::kamerton::tensorpack::TensorPack;
using ::kamerton::tensorpack::TensorPackFormatError;
using ::kamerton::tensorpack::TensorRecord;
using ::kamerton::tensorpack::write_tensor_pack;

} // namespace kamerton::kokkos::tensorpack
