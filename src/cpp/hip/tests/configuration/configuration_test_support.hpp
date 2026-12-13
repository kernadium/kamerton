#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/test_assertion_support.hpp"
#include "../engine/engine_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::configuration::configuration_test_support {

namespace configuration = kamerton::configuration;
namespace support = kamerton::hip::engine::test_support;

inline std::string graph_only_sha256() {
  return cryptography::sha256_hex(
      support::bytes(support::current_graph_payload));
}

inline std::string training_sha256() {
  return cryptography::sha256_hex(
      support::bytes(support::current_training_payload()));
}

using kamerton::test::expect;

template <typename Operation>
inline void expect_configuration_error(Operation &&operation,
                                       std::string_view message) {
  kamerton::test::expect_throws<configuration::ConfigurationError>(
      std::forward<Operation>(operation), message);
}

template <typename Operation>
inline void expect_configuration_error_message(Operation &&operation,
                                               std::string_view expected,
                                               std::string_view message) {
  kamerton::test::expect_throws_message<configuration::ConfigurationError>(
      std::forward<Operation>(operation), expected, message);
}

[[nodiscard]] inline std::vector<std::byte> bytes(std::string_view value) {
  return kamerton::test::bytes_of(value);
}

[[nodiscard]] inline std::vector<std::byte>
replace_once(const std::vector<std::byte> &source, std::string_view before,
             std::string_view after) {
  return kamerton::configuration::test_support::replace_once(source, before,
                                                             after);
}

[[nodiscard]] inline configuration::ParsedConfiguration
parse_with_observed_identity(const std::vector<std::byte> &payload) {
  return configuration::parse_configuration(
      payload, static_cast<std::uint64_t>(payload.size()),
      kamerton::cryptography::sha256_hex(payload));
}

inline void expect_parse_error_message(const std::vector<std::byte> &payload,
                                       std::string_view expected,
                                       std::string_view message) {
  expect_configuration_error_message(
      [&payload] { static_cast<void>(parse_with_observed_identity(payload)); },
      expected, message);
}

[[nodiscard]] inline configuration::AdmittedConfiguration
admit_with_observed_identity(const std::vector<std::byte> &payload) {
  return configuration::validate_configuration(
      parse_with_observed_identity(payload));
}

inline void expect_parse_refusal(const std::vector<std::byte> &payload,
                                 std::string_view message) {
  expect_configuration_error(
      [&payload] { static_cast<void>(parse_with_observed_identity(payload)); },
      message);
}

inline void expect_validation_refusal(const std::vector<std::byte> &payload,
                                      std::string_view message) {
  const configuration::ParsedConfiguration parsed =
      parse_with_observed_identity(payload);
  expect_configuration_error(
      [&parsed] {
        static_cast<void>(configuration::validate_configuration(parsed));
      },
      message);
}

inline void
expect_validation_error_message(const std::vector<std::byte> &payload,
                                std::string_view expected,
                                std::string_view message) {
  const configuration::ParsedConfiguration parsed =
      parse_with_observed_identity(payload);
  expect_configuration_error_message(
      [&parsed] {
        static_cast<void>(configuration::validate_configuration(parsed));
      },
      expected, message);
}

inline void expect_fp16_declaration_refusal(
    const std::vector<std::byte> &retained, std::string_view field,
    std::string_view admitted_identifier, std::string_view expected_message) {
  const std::string before = "\"" + std::string(field) + "\":\"" +
                             std::string(admitted_identifier) + "\"";
  const std::string after = "\"" + std::string(field) + "\":\"fp16\"";
  const std::vector<std::byte> payload = replace_once(retained, before, after);
  expect_validation_error_message(payload, expected_message,
                                  std::string(field) +
                                      " had the wrong authenticated refusal");

  const auto selected = [field](std::string_view candidate) {
    return field == candidate ? configuration::NumericDataType::fp16
                              : configuration::NumericDataType::fp32;
  };
  expect_configuration_error_message(
      [&] {
        static_cast<void>(configuration::ExecutionConfiguration(
            configuration::ExecutionTarget{
                .engine_id = "cpp_hip",
                .backend_id = "cpu_scalar",
                .provider_id = "project_owned_scalar",
                .configuration_id = "cpp_hip_cpu_scalar_fp32",
                .target_id = "cpu",
                .device_id = "host_cpu",
            },
            configuration::ExecutionDataTypes{
                .master = selected("master_dtype"),
                .compute = selected("compute_dtype"),
                .accumulation = selected("accumulation_dtype"),
                .storage = selected("storage_dtype"),
            },
            "forbid"));
      },
      expected_message, std::string(field) + " had the wrong typed refusal");
}

} // namespace kamerton::configuration::configuration_test_support
