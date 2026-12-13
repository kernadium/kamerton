#pragma once

#include <string>
#include <string_view>

#include "diagnostics_test_support.hpp"
#include "kamerton/configuration/initialization.hpp"

namespace kamerton::diagnostics::completed_reset_test_support {

inline constexpr std::string_view parameter_seed = "0x0000000000000123";

[[nodiscard]] inline configuration::AuthenticatedInitializationRecord
initialization(const configuration::AdmittedConfiguration &config) {
  return configuration::make_initialization_record(
      config.model_configuration(),
      configuration::test_support::initialization(0x123U),
      configuration::InitializationTensorReference(
          configuration::InitializationTensorRole::parameters,
          "initial.parameters", 1U, std::string(64U, 'e')),
      std::string(test_support::generation_identity),
      configuration::InitializationTensorReference(
          configuration::InitializationTensorRole::optimizer_state,
          "initial.optimizer", 1U, std::string(64U, 'f')));
}

} // namespace kamerton::diagnostics::completed_reset_test_support
