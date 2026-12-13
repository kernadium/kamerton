#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/current_golden_test_support.hpp"
#include "configuration_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/cryptography/sha256.hpp"

// Validates the .NET codec oracle payloads, byte-identical to
// ConfigurationCodecTestData in
// src/dotnet/Kamerton.Educational.Tests/Configuration/ConfigurationCodecTests.cs,
// and the current provisional golden configurations selected through the suite.
// Inner artifact references authenticate every generated payload before use.

using namespace kamerton::configuration::configuration_test_support;

namespace {

constexpr std::string_view oracle_training =
    R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"case1a_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":8,"intermediate_width":11,"model_width":8,"output_bias":false,"output_width":7,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612},"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"}})";
constexpr std::string_view oracle_graph_only =
    R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":{"accumulation_dtype":"fp64","backend_id":"none","compute_dtype":"bf16","configuration_id":"case1a_bf16","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"bf16","target_id":"none"},"model_configuration":{"block_count":2,"input_width":8,"intermediate_width":11,"model_width":8,"output_bias":false,"output_width":7,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":null})";

/** One payload fixed outside this codec: an inline oracle or a golden object.
 */
struct ConfigurationFixture final {
  std::string_view name;
  std::string_view inline_payload{};
  std::string_view roster_id{};
  std::optional<configuration::OptimizerVariant> variant;
};

constexpr auto adamw32 = configuration::OptimizerVariant::adamw32;
constexpr auto hybrid =
    configuration::OptimizerVariant::hybrid_blockwise_adamw8bit;

constexpr std::array<ConfigurationFixture, 8U> configuration_fixtures{{
    {.name = "oracle_training",
     .inline_payload = oracle_training,
     .variant = adamw32},
    {.name = "oracle_graph_only",
     .inline_payload = oracle_graph_only,
     .variant = std::nullopt},
    {.name = "golden_adversarial", .roster_id = "1-adv", .variant = adamw32},
    {.name = "golden_adamw32_mse", .roster_id = "2a", .variant = adamw32},
    {.name = "golden_adamw32_cross_entropy",
     .roster_id = "2b",
     .variant = adamw32},
    {.name = "golden_hybrid_cross_entropy",
     .roster_id = "3",
     .variant = hybrid},
    {.name = "golden_benign_mse", .roster_id = "1a", .variant = std::nullopt},
    {.name = "golden_benign_cross_entropy",
     .roster_id = "1b",
     .variant = std::nullopt},
}};

[[nodiscard]] std::vector<std::byte>
fixture_bytes(const ConfigurationFixture &fixture) {
  if (!fixture.inline_payload.empty()) {
    return bytes(fixture.inline_payload);
  }
  namespace current = kamerton::current_golden_test_support;
  const auto manifest = current::case_manifest(".", fixture.roster_id, "fp32");
  const auto payload = current::case_artifact(".", manifest, "configuration");
  return {payload.bytes().begin(), payload.bytes().end()};
}

/** One .NET oracle closed-record mutation: payload, replaced text, new text. */
struct OracleMutation final {
  std::string_view name;
  std::string_view payload;
  std::string_view before;
  std::string_view after;
};

constexpr std::array<OracleMutation, 12U> oracle_mutations{{
    {"tagged_graph_only_object", oracle_graph_only,
     R"("optimizer_configuration":null)",
     R"("optimizer_configuration":{"configuration_kind":"unknown_kind"})"},
    {"tagged_training_kind", oracle_training,
     R"("beta_two":0.9990000128746033,)",
     R"("beta_two":0.9990000128746033,"configuration_kind":"unknown_kind_b",)"},
    {"empty_optimizer_object", oracle_graph_only,
     R"("optimizer_configuration":null)", R"("optimizer_configuration":{})"},
    {"incomplete_training_branch", oracle_training,
     R"("beta_one":0.8999999761581421,)", ""},
    {"unknown_model_field", oracle_training,
     R"("rms_epsilon":9.5367431640625e-7})",
     R"("rms_epsilon":9.5367431640625e-7,"unknown":0})"},
    {"seed_is_not_a_model_field", oracle_training, R"("output_width":7,)",
     R"("output_width":7,"parameter_seed":"0x0000000000000123",)"},
    {"loss_is_not_a_model_field", oracle_training,
     R"("intermediate_width":11,)",
     R"("intermediate_width":11,"loss_identity":"softmax_cross_entropy",)"},
    {"batch_is_not_a_model_field", oracle_training,
     R"("model_configuration":{)", R"("model_configuration":{"batch_size":4,)"},
    {"workload_branch_is_required", oracle_training,
     R"(,"workload_configuration":{"batch_size":4,"loss_identity":"softmax_cross_entropy"})",
     ""},
    {"nullable_loss_field_is_required", oracle_training,
     R"(,"loss_identity":"softmax_cross_entropy")", ""},
    {"workload_is_closed", oracle_training, R"("batch_size":4,)",
     R"("batch_size":4,"extra":0,)"},
    {"positive_workload_batch", oracle_training, R"("batch_size":4,)",
     R"("batch_size":0,)"},
}};

TEST_CASE("Should admit and reserialize exact bytes when a namespace optimizer "
          "section is written") {
  for (const auto &fixture : configuration_fixtures) {
    CAPTURE(fixture.name);
    // Given: one authored oracle or runtime-authenticated current golden
    // payload.
    const std::vector<std::byte> payload = fixture_bytes(fixture);
    expect(!payload.empty(), "configuration fixture is empty");
    // When: the configuration codec admits the exact bytes.
    const auto admitted = admit_with_observed_identity(payload);
    // Then: the branch is typed exactly and serialization reproduces the
    // identical bytes.
    const auto &optimizer = admitted.optimizer_configuration();
    expect(optimizer.has_value() == fixture.variant.has_value() &&
               (!optimizer.has_value() ||
                optimizer->optimizer_variant() == *fixture.variant),
           "admitted optimizer branch differs from the selected payload");
    expect(configuration::serialize_configuration(admitted) == payload,
           "serialization changed the selected configuration bytes");
  }
}

TEST_CASE("Should reject a payload when an oracle closed record is violated") {
  for (const auto &mutation : oracle_mutations) {
    CAPTURE(mutation.name);
    // Given: one .NET oracle mutation, authenticated at its own identity.
    const std::vector<std::byte> mutated =
        replace_once(bytes(mutation.payload), mutation.before, mutation.after);
    // When: expect_configuration_error exercises the stated case inputs.
    // Then: the closed graph-only or training record refuses it.
    expect_configuration_error(
        [&mutated] {
          static_cast<void>(admit_with_observed_identity(mutated));
        },
        "a violated closed configuration record was admitted");
  }
}

} // namespace
