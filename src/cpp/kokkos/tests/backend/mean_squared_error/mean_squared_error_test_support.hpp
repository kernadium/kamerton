#pragma once

#include <array>
#include <string>
#include <string_view>

#include "../kokkos_device_test_support.hpp"

namespace kamerton::kokkos::backend::test_support {

/** Fresh prediction/target storage for the four positive-stride MSE layouts. */
class MeanSquaredErrorLayoutFixture final {
public:
  DeviceMatrixLayouts prediction;
  DeviceMatrixLayouts target;

  explicit MeanSquaredErrorLayoutFixture(std::string_view label_prefix)
      : prediction(std::array<float, 4U>{1, 3, -1, 1}, 2U, 2U,
                   std::string(label_prefix) + "prediction"),
        target(std::array<float, 4U>{0, 1, 2, -1}, 2U, 2U,
               std::string(label_prefix) + "target") {}

  void require_unchanged_sentinels() const {
    prediction.require_unchanged_sentinels("MSE prediction");
    target.require_unchanged_sentinels("MSE target");
  }
};

} // namespace kamerton::kokkos::backend::test_support
