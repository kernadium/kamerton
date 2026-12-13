#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"

namespace configuration = kamerton::kokkos::configuration;
namespace cryptography = kamerton::cryptography;

namespace {

// Current-format parser fixture, not a registered execution route or golden.
constexpr std::string_view configuration_text =
    R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"model_configuration":{"block_count":1,"input_width":2,"intermediate_width":4,"model_width":3,"output_bias":true,"output_width":2,"rms_epsilon":0.000001},"optimizer_configuration":null,"workload_configuration":{"batch_size":2,"loss_identity":"mean_squared_error"}})";

[[nodiscard]] std::vector<std::byte> bytes(std::string_view text) {
  const auto view = std::as_bytes(std::span(text.data(), text.size()));
  return {view.begin(), view.end()};
}

[[nodiscard]] configuration::ParsedConfiguration
parse(const std::vector<std::byte> &value) {
  return configuration::parse_configuration(
      value, static_cast<std::uint64_t>(value.size()),
      cryptography::sha256_hex(value));
}

} // namespace

TEST_CASE(
    "Should retain separate model and workload when current configuration "
    "is admitted") {
  // Given: a current-format authenticated configuration without a model seed.
  const auto source = bytes(configuration_text);

  // When: the existing shared parser admits and plans the configuration.
  const auto admitted = configuration::validate_configuration(parse(source));
  const auto plan =
      configuration::plan_parameter_shapes(admitted.model_configuration());

  // Then: canonical bytes and separate workload authority survive unchanged.
  CHECK(configuration::serialize_configuration(admitted) == source);
  REQUIRE(admitted.workload_configuration().has_value());
  CHECK(admitted.workload_configuration()->batch_size() == 2);
  CHECK(admitted.workload_configuration()->loss_identity() ==
        configuration::LossIdentity::mean_squared_error);
  CHECK_FALSE(admitted.optimizer_configuration().has_value());
  CHECK(plan.size() == 8U);
  CHECK(plan.at(0U).name().canonical_name() == "input_projection.weight");
  CHECK(plan.at(7U).name().canonical_name() == "output_projection.bias");
}

TEST_CASE("Should reject invalid identity before syntax when configuration "
          "bytes are unauthenticated") {
  // Given: malformed bytes whose claimed byte count or digest is wrong.
  const auto source = bytes("not-json");
  const auto digest = cryptography::sha256_hex(source);

  // When: either external identity differs from the complete input.
  // Then: authentication refuses before the syntax parser is entered.
  CHECK_THROWS_WITH_AS(static_cast<void>(configuration::parse_configuration(
                           source, source.size() + 1U, digest)),
                       "configuration byte count mismatch",
                       configuration::ConfigurationError);
  CHECK_THROWS_WITH_AS(static_cast<void>(configuration::parse_configuration(
                           source, source.size(), std::string(64U, '0'))),
                       "configuration SHA-256 mismatch",
                       configuration::ConfigurationError);
}

TEST_CASE(
    "Should retain private authenticated bytes when caller storage changes") {
  // Given: a parsed snapshot of valid current configuration bytes.
  auto source = bytes(configuration_text);
  const auto expected = source;
  const auto parsed = parse(source);

  // When: the caller mutates its buffer before typed admission.
  source.front() = std::byte{'['};
  const auto admitted = configuration::validate_configuration(parsed);

  // Then: serialization returns the private snapshot rather than caller bytes.
  CHECK(configuration::serialize_configuration(admitted) == expected);
}

TEST_CASE(
    "Should authenticate a request seed when initialization input is closed") {
  // Given: seed bytes separate from model and workload configuration.
  const auto source = bytes(R"({"parameter_seed":"0x0123456789abcdef"})");
  const auto digest = cryptography::sha256_hex(source);

  // When: the shared admission operation authenticates the complete input.
  const auto initialization =
      configuration::parse_initialization_input(source, source.size(), digest);

  // Then: the exact unsigned seed and original byte identity remain available.
  CHECK(initialization.parameter_seed() == UINT64_C(0x0123456789abcdef));
  CHECK(initialization.sha256() == digest);
}

TEST_CASE(
    "Should refuse malformed seed records when their bytes authenticate") {
  // Given: adjacent malformed or noncanonical initialization-input records.
  for (const std::string_view text :
       {R"({"parameter_seed":"0x0123456789abcdeF"})",
        R"({"parameter_seed":"0x1"})", R"({"parameter_seed":1})",
        R"({"parameter_seed":"0x0123456789abcdef","unknown":0})",
        R"({ "parameter_seed":"0x0123456789abcdef"})"}) {
    CAPTURE(text);
    const auto source = bytes(text);

    // When: their actual complete byte identities pass authentication.
    // Then: closed-shape, canonical encoding and seed syntax still refuse.
    CHECK_THROWS_AS(
        static_cast<void>(configuration::parse_initialization_input(
            source, source.size(), cryptography::sha256_hex(source))),
        configuration::ConfigurationError);
  }
}

TEST_CASE(
    "Should preserve model identity when workload batch and loss change") {
  // Given: one graph shape with separately admitted execution workloads.
  const configuration::ModelConfiguration model(2, 3, 4, 1, 2, true, 1.0e-6);
  const auto regression =
      kamerton::configuration::test_support::graph_configuration(model, 2);

  // When: the other workload changes both batch size and target semantics.
  const auto classification =
      kamerton::configuration::test_support::graph_configuration(
          model, 7, configuration::LossIdentity::softmax_cross_entropy);

  // Then: the model stays equal while authenticated workload identity changes.
  CHECK(regression.model_configuration() ==
        classification.model_configuration());
  CHECK(regression.configuration_sha256() !=
        classification.configuration_sha256());
  CHECK(regression.workload_configuration()->batch_size() == 2);
  CHECK(classification.workload_configuration()->batch_size() == 7);
  CHECK(classification.workload_configuration()->loss_identity() ==
        configuration::LossIdentity::softmax_cross_entropy);
}

TEST_CASE(
    "Should distinguish initialization authority when request seeds differ") {
  // Given: the same graph without a model-owned parameter seed.
  const auto admitted =
      configuration::validate_configuration(parse(bytes(configuration_text)));
  const auto before = configuration::serialize_configuration(admitted);
  const auto first = kamerton::configuration::test_support::initialization(0U);

  // When: a second authenticated request carries a different seed.
  const auto second = kamerton::configuration::test_support::initialization(7U);

  // Then: seed and byte authority differ without mutating configuration bytes.
  CHECK(first.parameter_seed() == 0U);
  CHECK(second.parameter_seed() == 7U);
  CHECK(first.sha256() != second.sha256());
  CHECK(configuration::serialize_configuration(admitted) == before);
}
