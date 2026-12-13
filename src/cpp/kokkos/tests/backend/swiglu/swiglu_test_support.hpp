#pragma once

#include "doctest/doctest.h"

#include <array>
#include <string>
#include <string_view>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/swiglu_forward.hpp"

namespace kamerton::kokkos::backend::test_support {

[[nodiscard]] inline std::array<UploadedView<float>, 2U>
upload_unit_swiglu_pair(std::string_view label_prefix) {
  return {uploaded_matrix({2}, 1U, 1U, std::string(label_prefix) + "_up"),
          uploaded_matrix({32}, 1U, 1U, std::string(label_prefix) + "_gate")};
}

inline void
require_stale_swiglu_caches(const DeviceSwiGluForwardResult &state) {
  CHECK_FALSE(state.backward_cache().available());
  require_each_error(
      DeviceErrorCode::stale_or_missing_cache,
      [&] {
        static_cast<void>(state.backward_cache().require().up_projection);
      },
      [&] {
        static_cast<void>(state.backward_cache().require().gate_projection);
      });
}

} // namespace kamerton::kokkos::backend::test_support
