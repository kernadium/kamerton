#pragma once

#include "doctest/doctest.h"

#include <string_view>

#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

namespace kamerton::optimizer::test_support {

inline void
expect_artifact_error(auto &&action,
                      representation::ArtifactErrorCode expected_code,
                      std::string_view expected_message) {
  bool caught = false;
  try {
    action();
  } catch (const representation::ArtifactError &error) {
    caught = true;
    CHECK(error.code() == expected_code);
    CHECK(std::string_view(error.what()) == expected_message);
  }
  CHECK(caught);
}

} // namespace kamerton::optimizer::test_support
