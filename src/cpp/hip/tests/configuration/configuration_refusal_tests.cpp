#include "doctest/doctest.h"

#include "configuration_test_support.hpp"

using namespace kamerton::configuration::configuration_test_support;

namespace {

TEST_CASE("Should separate utf8 syntax from closed semantics when json is "
          "canonical") {
  // Given: canonical UTF-8 and canonical escaped-string values that violate
  // only the closed execution or top-level schema
  const std::vector<std::byte> retained =
      support::bytes(support::current_graph_payload);
  const std::vector<std::byte> unicode_identifier = replace_once(
      retained, "\"device_id\":\"none\"", "\"device_id\":\"nøne\"");
  const std::vector<std::byte> escaped_unknown = replace_once(
      retained, "\"workload_configuration\":",
      "\"unknown\":\"line\\nfeed€😀\",\"workload_configuration\":");
  // When: parsing checks strict UTF-8 and RFC 8785 before typed validation
  const configuration::ParsedConfiguration parsed_unicode =
      parse_with_observed_identity(unicode_identifier);
  const configuration::ParsedConfiguration parsed_escape =
      parse_with_observed_identity(escaped_unknown);
  // Then: syntax succeeds while semantic closure independently refuses both
  expect_configuration_error(
      [&parsed_unicode] {
        static_cast<void>(
            configuration::validate_configuration(parsed_unicode));
      },
      "non-ASCII execution identifier was semantically validated");
  expect_configuration_error(
      [&parsed_escape] {
        static_cast<void>(configuration::validate_configuration(parsed_escape));
      },
      "unknown escaped-string field was semantically validated");
}

TEST_CASE("Should reject during parse when json nesting is excessive") {
  // Given: an authenticated canonical envelope with a deeply nested unknown
  // value that cannot belong to the closed configuration schema
  std::string document =
      "{\"contract_id\":\"kamerton:configuration:1.0\",\"unknown\":";
  document.append(128U, '[');
  document += "null";
  document.append(128U, ']');
  document.push_back('}');
  const std::vector<std::byte> nested = bytes(document);
  // When: the generic syntactic parser traverses that invalid value
  // Then: it refuses through the typed boundary before exhausting the stack
  expect_configuration_error(
      [&nested] { static_cast<void>(parse_with_observed_identity(nested)); },
      "excessively nested configuration JSON was parsed");
}

TEST_CASE(
    "Should reject during validation when semantic contract is violated") {
  // Given: canonical documents with invalid bounds, types, discriminants,
  // closed-branch fields, and cross-field values
  const std::vector<std::byte> graph =
      support::bytes(support::current_graph_payload);
  const std::vector<std::byte> training =
      support::bytes(support::current_training_payload());
  const std::vector<std::byte> invalid_bound =
      replace_once(graph, "\"block_count\":2", "\"block_count\":100000001");
  const std::vector<std::byte> invalid_type =
      replace_once(graph, "\"output_bias\":true", "\"output_bias\":0");
  const std::vector<std::byte> invalid_discriminant =
      replace_once(graph, "\"loss_identity\":\"mean_squared_error\"",
                   "\"loss_identity\":\"unknown_loss\"");
  const std::vector<std::byte> branch_crossing = replace_once(
      graph, "\"optimizer_configuration\":null",
      "\"optimizer_configuration\":{\"optimizer_variant\":\"adamw32\"}");
  std::vector<std::byte> invalid_cross_field =
      replace_once(training, "\"learning_rate\":0.009999999776482582",
                   "\"learning_rate\":2");
  invalid_cross_field =
      replace_once(invalid_cross_field, "\"weight_decay\":0.10000000149011612",
                   "\"weight_decay\":1");
  const std::vector<std::byte> unstable_materialization =
      replace_once(training, "\"learning_rate\":0.009999999776482582",
                   "\"learning_rate\":0.0100000001");
  // When: syntax succeeds and each record reaches semantic validation
  // Then: the independent semantic operation rejects every invalid record
  expect_validation_refusal(invalid_bound,
                            "out-of-range block count was validated");
  expect_validation_refusal(invalid_type, "numeric output_bias was validated");
  expect_validation_refusal(invalid_discriminant,
                            "unknown loss identity was validated");
  expect_validation_refusal(
      branch_crossing, "graph-only branch with a training field was validated");
  expect_validation_refusal(
      invalid_cross_field,
      "invalid optimizer cross-field product was validated");
  expect_validation_refusal(unstable_materialization,
                            "unstable binary32 materialization was validated");
}

TEST_CASE("Should reject when typed configuration leaves its closed domain") {
  // Given: authenticated and directly constructed out-of-domain values
  const std::vector<std::byte> retained =
      support::bytes(support::current_training_payload());
  const std::vector<std::byte> wrong_master = replace_once(
      retained, "\"master_dtype\":\"fp32\"", "\"master_dtype\":\"fp64\"");
  // When: the public typed boundary validates those values
  // Then: both invalid forms are refused
  const configuration::ParsedConfiguration parsed_wrong_master =
      parse_with_observed_identity(wrong_master);
  expect_configuration_error(
      [&parsed_wrong_master] {
        static_cast<void>(
            configuration::validate_configuration(parsed_wrong_master));
      },
      "fp64 primary parameter type was admitted");
  expect_configuration_error(
      [] {
        static_cast<void>(configuration::ModelConfiguration(
            std::numeric_limits<std::int32_t>::max(),
            std::numeric_limits<std::int32_t>::max(),
            std::numeric_limits<std::int32_t>::max(), 100'000'000,
            std::numeric_limits<std::int32_t>::max(), true, 1.0e-6));
      },
      "overflowing parameter inventory was admitted");
}

TEST_CASE("Should refuse fp16 when parameter or execution dtype is declared") {
  // Given: every dtype field at both authenticated and typed boundaries.
  const std::vector<std::byte> retained =
      support::bytes(support::current_training_payload());
  struct RefusalCase final {
    std::string_view field;
    std::string_view admitted_identifier;
    std::string_view expected_message;
  };
  constexpr RefusalCase cases[]{
      {"master_dtype", "fp32", "fp16_not_in_training_recipe"},
      {"compute_dtype", "fp32", "fp16_not_in_training_recipe"},
      {"accumulation_dtype", "fp64", "fp16_not_in_training_recipe"},
      {"storage_dtype", "fp32", "fp16_not_in_training_recipe"},
  };

  // When: each recognized fp16 token reaches both declaration paths.
  for (const RefusalCase &test_case : cases) {
    // Then: both paths refuse the field with the same stable diagnostic.
    expect_fp16_declaration_refusal(retained, test_case.field,
                                    test_case.admitted_identifier,
                                    test_case.expected_message);
  }
}

TEST_CASE(
    "Should preserve authenticated value when caller mutates its buffers") {
  // Given: mutable source and returned buffers around an authenticated value
  std::vector<std::byte> payload =
      support::bytes(support::current_training_payload());
  const std::vector<std::byte> expected = payload;
  const configuration::ParsedConfiguration parsed =
      configuration::parse_configuration(
          payload, static_cast<std::uint64_t>(payload.size()),
          training_sha256());
  // When: the caller mutates its source before validation and a serialized copy
  payload.front() = static_cast<std::byte>('[');
  const configuration::AdmittedConfiguration admitted =
      configuration::validate_configuration(parsed);
  std::vector<std::byte> first =
      configuration::serialize_configuration(admitted);
  first.front() = static_cast<std::byte>('[');
  // Then: the admitted value retains privately owned canonical bytes
  expect(configuration::serialize_configuration(admitted) == expected,
         "authenticated bytes escaped mutable ownership");
}

} // namespace
