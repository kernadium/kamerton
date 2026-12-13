#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "configuration_test_support.hpp"

using namespace kamerton::configuration::configuration_test_support;

TEST_CASE("Should reject embedded execution-mode selectors when configuration "
          "round trips") {
  // Given: an eleven-field source configuration, with no hardware query.
  const auto payload = support::bytes(support::current_graph_payload);
  // When: actual shared configuration authentication, validation and
  // serialization run.
  const auto admitted = admit_with_observed_identity(payload);
  // Then: exact mode-less bytes return, with the numerical fields preserved.
  CHECK(configuration::serialize_configuration(admitted) == payload);
  CHECK(admitted.execution_configuration().data_types().compute ==
        configuration::NumericDataType::bf16);
  CHECK(admitted.execution_configuration().data_types().accumulation ==
        configuration::NumericDataType::fp64);
  for (const std::string selector : {"execution_mode", "repeatability"}) {
    std::string with_selector(support::current_graph_payload);
    const std::string anchor = selector == "execution_mode"
                                   ? "\"master_dtype\":"
                                   : "\"storage_dtype\":";
    support::replace_once(with_selector, anchor,
                          "\"" + selector + "\":\"repeatable\"," + anchor);
    // Given: the independently constructed input above.
    // When: an unknown selector field has an authentic digest, not corrupt
    // bytes.
    // Then: closed-shape admission refuses rather than interpreting an alias.
    CHECK_THROWS_WITH_AS(static_cast<void>(admit_with_observed_identity(
                             support::bytes(with_selector))),
                         "execution_configuration fields are incomplete or "
                         "unknown",
                         configuration::ConfigurationError);
  }
  std::string invalid_utf8(support::current_graph_payload);
  support::replace_once(invalid_utf8, "\"backend_id\":\"none\"",
                        "\"backend_id\":\"" +
                            std::string(1U, static_cast<char>(0xff)) + "\"");
  // Given: the independently constructed input above.
  // When: the production admission reads that input.
  // Then: closed-shape admission enforces strict UTF-8 validation.
  CHECK_THROWS_AS(static_cast<void>(admit_with_observed_identity(
                      support::bytes(invalid_utf8))),
                  configuration::ConfigurationError);
}

namespace {

TEST_CASE("Should match current bytes when both configuration branches are "
          "admitted") {
  // Given: retained graph-only and training configuration identities
  const std::vector<std::byte> graph_bytes =
      support::bytes(support::current_graph_payload);
  // When: each retained branch is authenticated, parsed, and validated
  const configuration::AdmittedConfiguration graph =
      configuration::validate_configuration(configuration::parse_configuration(
          graph_bytes, static_cast<std::uint64_t>(graph_bytes.size()),
          graph_only_sha256()));
  // Then: typed values and serialization reproduce both current branches
  expect(!graph.optimizer_configuration().has_value(),
         "graph-only optimizer is present");
  expect(graph.model_configuration().model_width() == 64,
         "graph model width mismatch");
  expect(graph.model_configuration().output_bias(),
         "graph output bias mismatch");
  expect(configuration::serialize_configuration(graph) == graph_bytes,
         "graph-only bytes did not round-trip");
  const std::vector<std::byte> training_bytes =
      support::bytes(support::current_training_payload());
  const configuration::AdmittedConfiguration training =
      configuration::validate_configuration(configuration::parse_configuration(
          training_bytes, static_cast<std::uint64_t>(training_bytes.size()),
          training_sha256()));
  if (!training.optimizer_configuration().has_value()) {
    throw std::runtime_error("training optimizer is absent");
  }
  const configuration::OptimizerConfiguration &optimizer =
      training.optimizer_configuration().value();
  expect(optimizer.optimizer_variant() ==
             configuration::OptimizerVariant::adamw32,
         "optimizer variant mismatch");
  expect(std::bit_cast<std::uint32_t>(optimizer.learning_rate()) ==
             0x3c23'd70aU,
         "learning-rate binary32 materialization mismatch");
  expect(training.execution_configuration().target().configuration_id ==
             "scen001_adamw32_mse_biasless_fp32",
         "training execution identity mismatch");
  expect(training.configuration_sha256() == training_sha256(),
         "training authenticated digest mismatch");
  expect(configuration::serialize_configuration(training) == training_bytes,
         "training bytes did not round-trip");
}

TEST_CASE("Should accept ecmascript spelling when binary64 boundaries are in "
          "model fields") {
  // Given: canonical ECMAScript spellings at binary64 boundary values
  const std::vector<std::byte> retained =
      support::bytes(support::current_graph_payload);
  const std::vector<std::byte> decimal_boundary =
      replace_once(retained, "9.5367431640625e-7", "0.000001");
  // When: each authenticated spelling is parsed into the typed model
  const configuration::AdmittedConfiguration decimal =
      admit_with_observed_identity(decimal_boundary);
  // Then: values and their canonical source spellings round-trip exactly
  expect(decimal.model_configuration().rms_epsilon() == 1.0e-6,
         "lower fixed-notation boundary mismatch");
  expect(configuration::serialize_configuration(decimal) == decimal_boundary,
         "fixed boundary did not round-trip");
  const std::vector<std::byte> minimum_subnormal =
      replace_once(retained, "9.5367431640625e-7", "5e-324");
  const configuration::AdmittedConfiguration subnormal =
      admit_with_observed_identity(minimum_subnormal);
  expect(subnormal.model_configuration().rms_epsilon() ==
             std::numeric_limits<double>::denorm_min(),
         "minimum subnormal did not materialize");
  expect(configuration::serialize_configuration(subnormal) == minimum_subnormal,
         "minimum subnormal did not round-trip");
}

TEST_CASE("Should match rfc8785 midpoint when binary64 is serialized") {
  // Given: one midpoint-sensitive spelling confirmed by independent RFC 8785
  // peers
  const std::vector<std::byte> payload =
      replace_once(support::bytes(support::current_graph_payload),
                   "9.5367431640625e-7", "102718312891539.62");
  // When: the public parse, validation, and serialization path materializes it
  const configuration::AdmittedConfiguration admitted =
      admit_with_observed_identity(payload);
  // Then: the selected binary64 bits and exact spelling both remain identical
  expect(std::bit_cast<std::uint64_t>(
             admitted.model_configuration().rms_epsilon()) ==
             0x42d7'5afe'2351'24e8ULL,
         "midpoint binary64 bits mismatch");
  expect(configuration::serialize_configuration(admitted) == payload,
         "midpoint canonical spelling mismatch");
}

TEST_CASE("Should preserve exact refusal when number lexeme is incomplete") {
  // Given: authenticated number mutations with malformed integer, fraction,
  // and exponent components
  const std::vector<std::byte> retained =
      support::bytes(support::current_graph_payload);
  struct Refusal final {
    std::string_view spelling;
    std::string_view expected;
    std::string_view message;
  };
  constexpr Refusal cases[]{{"01", "configuration number has a leading zero",
                             "leading-zero diagnostic changed"},
                            {"1.", "configuration number has an empty fraction",
                             "empty-fraction diagnostic changed"},
                            {"1e", "configuration number has an empty exponent",
                             "empty-exponent diagnostic changed"}};
  // When: each mutation reaches the canonical number lexer
  for (const Refusal &test_case : cases) {
    const std::vector<std::byte> payload =
        replace_once(retained, "9.5367431640625e-7", test_case.spelling);
    // Then: the component-specific refusal remains observable
    expect_parse_error_message(payload, test_case.expected, test_case.message);
  }
}

TEST_CASE("Should reject before parsing when outer identity is invalid") {
  // Given: retained configuration bytes with invalid outer identity variants
  const std::vector<std::byte> retained =
      support::bytes(support::current_training_payload());
  // When: parsing authenticates byte count and digest before JSON work
  // Then: each invalid outer identity is refused
  expect_configuration_error(
      [&retained] {
        static_cast<void>(configuration::parse_configuration(
            retained, static_cast<std::uint64_t>(retained.size() + 1U),
            training_sha256()));
      },
      "wrong configuration byte count was admitted");
  expect_configuration_error(
      [&retained] {
        static_cast<void>(configuration::parse_configuration(
            retained, static_cast<std::uint64_t>(retained.size()),
            "45767F7025D5DFA16999E5834577A336666C7406E3246CA5E37AAC1FD3D7373"
            "1"));
      },
      "uppercase configuration digest was admitted");
  expect_configuration_error(
      [&retained] {
        static_cast<void>(configuration::parse_configuration(
            retained, static_cast<std::uint64_t>(retained.size()),
            "05767f7025d5dfa16999e5834577a336666c7406e3246ca5e37aac1fd3d7373"
            "1"));
      },
      "wrong configuration digest was admitted");
}

TEST_CASE("Should reject during parse when canonical json is violated") {
  // Given: authenticated mutations that violate canonical JSON
  const std::vector<std::byte> retained =
      support::bytes(support::current_graph_payload);
  // When: each mutated document is parsed through the public facade
  // Then: none crosses the syntactic configuration boundary
  std::vector<std::byte> newline = retained;
  newline.push_back(static_cast<std::byte>('\n'));
  expect_parse_refusal(newline, "trailing newline was admitted");
  const std::vector<std::byte> duplicate = replace_once(
      retained, "{\"contract_id\":",
      "{\"contract_id\":\"kamerton:configuration:1.0\",\"contract_id\":");
  expect_parse_refusal(duplicate, "duplicate field was admitted");
  const std::vector<std::byte> noncanonical_number =
      replace_once(retained, "9.5367431640625e-7", "0.00000095367431640625");
  expect_parse_refusal(noncanonical_number,
                       "noncanonical number spelling was admitted");
  const std::vector<std::byte> invalid_utf8{static_cast<std::byte>(0xffU)};
  expect_parse_refusal(invalid_utf8, "invalid UTF-8 was admitted");
  const std::vector<std::byte> noncanonical_escape = replace_once(
      retained, "\"device_id\":\"none\"", "\"device_id\":\"n\\u00f8ne\"");
  expect_parse_refusal(noncanonical_escape,
                       "noncanonical Unicode escape was admitted");
}

TEST_CASE("Should reject during parse when contract envelope is invalid") {
  // Given: canonical documents that cannot identify the current contract
  const std::vector<std::byte> retained =
      support::bytes(support::current_graph_payload);
  const std::vector<std::byte> non_object = bytes("null");
  const std::vector<std::byte> missing_contract = bytes("{}");
  const std::vector<std::byte> wrong_contract_type =
      bytes("{\"contract_id\":0}");
  const std::vector<std::byte> unknown_contract = replace_once(
      retained, "kamerton:configuration:1.0", "kamerton:configuration:2.0");
  // When: each authenticated document reaches shallow contract admission
  // Then: parsing refuses before any family field is interpreted
  expect_parse_refusal(non_object, "non-object configuration was parsed");
  expect_parse_refusal(missing_contract,
                       "configuration without contract_id was parsed");
  expect_parse_refusal(
      wrong_contract_type,
      "configuration with a non-string contract_id was parsed");
  expect_parse_refusal(unknown_contract,
                       "configuration with an unknown contract_id was parsed");
}

} // namespace
