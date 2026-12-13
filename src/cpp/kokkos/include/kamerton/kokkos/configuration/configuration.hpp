#pragma once

#include "kamerton/configuration/configuration.hpp"

namespace kamerton::kokkos::configuration {

using ::kamerton::configuration::AdmittedConfiguration;
using ::kamerton::configuration::AuthenticatedInitializationInput;
using ::kamerton::configuration::ConfigurationError;
using ::kamerton::configuration::ConfigurationRecord;
using ::kamerton::configuration::ExecutionConfiguration;
using ::kamerton::configuration::identifier;
using ::kamerton::configuration::LossIdentity;
using ::kamerton::configuration::ModelConfiguration;
using ::kamerton::configuration::NumericDataType;
using ::kamerton::configuration::OptimizerConfiguration;
using ::kamerton::configuration::OptimizerVariant;
using ::kamerton::configuration::parse_configuration;
using ::kamerton::configuration::parse_initialization_input;
using ::kamerton::configuration::ParsedConfiguration;
using ::kamerton::configuration::serialize_configuration;
using ::kamerton::configuration::validate_configuration;
using ::kamerton::configuration::WorkloadConfiguration;

} // namespace kamerton::kokkos::configuration
