#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

#include "../../source/optimizer/persistence/persistence_internal.hpp"
#include "../engine/engine_test_support.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/optimizer/optimizer.hpp"
#include "kamerton/hip/runner/initialization.hpp"

namespace {
namespace config = kamerton::configuration;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace support = engine::test_support;

[[nodiscard]] std::string training_text() {
  auto result = support::tiny_payload(true, 1U);
  support::replace_once(result, "\"optimizer_configuration\":null",
                        "\"optimizer_configuration\":" +
                            std::string(support::current_optimizer_payload));
  return result;
}

[[nodiscard]] config::AuthenticatedInitializationRecord
record(const config::AdmittedConfiguration &configuration,
       const engine::InitializedEngine &initialized) {
  const auto dump = engine::dump_state(initialized);
  return config::make_initialization_record(
      configuration.model_configuration(),
      support::initialization(0xffff'ffff'ffff'ffffULL),
      config::InitializationTensorReference(
          config::InitializationTensorRole::parameters,
          "initial/parameters.tensorpack", dump.artifact().byte_count(),
          dump.artifact().sha256()),
      initialized.parameter_generation_identity().value(), std::nullopt);
}

TEST_CASE("Should isolate model identity when workload and optimizer execution "
          "vary") {
  // Given: the same architecture with independent run fields.
  const auto first = support::admit_payload(training_text());
  auto changed = training_text();
  support::replace_once(changed, "\"batch_size\":1", "\"batch_size\":7");
  support::replace_once(changed, "\"loss_identity\":\"mean_squared_error\"",
                        "\"loss_identity\":null");
  support::replace_once(changed, "\"learning_rate\":0.009999999776482582",
                        "\"learning_rate\":0.5");
  support::replace_once(changed, "\"compute_dtype\":\"bf16\"",
                        "\"compute_dtype\":\"fp32\"");
  // When: both closed configurations are admitted.
  const auto second = support::admit_payload(changed);
  // Then: complete configuration identity changes; model and compatibility do
  // not.
  support::expect(first.configuration_sha256() != second.configuration_sha256(),
                  "run identity did not change");
  support::expect(config::model_sha256(first.model_configuration()) ==
                      config::model_sha256(second.model_configuration()),
                  "run field leaked into model identity");
  support::expect(config::optimizer_state_compatibility(first).sha256() ==
                      config::optimizer_state_compatibility(second).sha256(),
                  "compatible run change was rejected");
  support::expect(
      second.workload_configuration().has_value() &&
          second.workload_configuration()->batch_size() == 7 &&
          !second.workload_configuration()->loss_identity().has_value(),
      "prediction-only workload changed");
}

TEST_CASE("Should reject unknown and invalid fields when configuration is "
          "admitted") {
  // Given: configuration input mutated with an unknown model seed, tagged
  // optimizer, or zero batch size.
  const std::array<std::pair<std::string_view, std::string_view>, 3U> mutations{
      {{"\"rms_epsilon\":",
        "\"parameter_seed\":\"0x0000000000000000\",\"rms_epsilon\":"},
       {"\"optimizer_configuration\":null",
        "\"optimizer_configuration\":{\"configuration_kind\":\"graph_only_"
        "configuration\"}"},
       {"\"batch_size\":1", "\"batch_size\":0"}}};
  // When: configuration admission consumes each mutated payload.
  for (std::size_t row = 0U; row < mutations.size(); ++row) {
    CAPTURE(row);
    auto text = support::tiny_payload(true, 1U);
    support::replace_once(text, mutations[row].first, mutations[row].second);
    // Then: every unknown or invalid field refuses through configuration
    // admission.
    CHECK_THROWS_AS(static_cast<void>(support::admit_payload(text)),
                    config::ConfigurationError);
  }
}

TEST_CASE("Should preserve exact seed and lineage when ordinary initialization "
          "is authenticated") {
  // Given: uint64 maximum carried independently of model configuration.
  const auto configuration = support::tiny_configuration();
  const auto input = support::initialization(0xffff'ffff'ffff'ffffULL);
  const auto initialized = engine::initialize(configuration, input);
  const auto original = record(configuration, initialized);
  // When: the ordinary record passes byte-count, digest and closed canonical
  // parsing.
  const auto restored = config::parse_initialization_record(
      original.canonical_bytes(), original.canonical_bytes().size(),
      original.sha256());
  // Then: seed, model, historical parameter reference and original generation
  // survive.
  support::expect(restored.parameter_seed() ==
                      std::numeric_limits<std::uint64_t>::max(),
                  "seed was narrowed");
  support::expect(restored.parameter_seed_identity() == "0xffffffffffffffff",
                  "seed text changed");
  support::expect(restored.model_sha256() ==
                      config::model_sha256(configuration.model_configuration()),
                  "model lineage changed");
  support::expect(restored.canonical_bytes() == original.canonical_bytes(),
                  "record did not round trip");
  support::expect(!restored.initial_state_tensorpack().has_value(),
                  "graph initialization invented optimizer state");
  auto corrupt = original.canonical_bytes();
  corrupt.back() = std::byte{' '};
  CHECK_THROWS_AS(static_cast<void>(config::parse_initialization_record(
                      corrupt, corrupt.size(), original.sha256())),
                  config::ConfigurationError);
}

TEST_CASE("Should enforce initialization input closure when seed spelling or "
          "identity changes") {
  // Given: unknown, overflowing, mistyped and noncanonical seed documents.
  constexpr std::array<std::string_view, 5U> rows{
      R"({"parameter_seed":"0xFFFFFFFFFFFFFFFF"})",
      R"({"parameter_seed":"0x00000000000000000"})", R"({"parameter_seed":1})",
      R"({"parameter_seed":"0x0000000000000000","unknown":0})",
      R"({"parameter_seed":"0x0000000000000000"} )"};
  // When: initialization admission consumes each authenticated schema defect.
  for (std::size_t row = 0U; row < rows.size(); ++row) {
    CAPTURE(row);
    const auto bytes = support::bytes(rows[row]);
    // Then: authenticating the mutated bytes does not waive their closed
    // schema.
    CHECK_THROWS_AS(
        static_cast<void>(config::parse_initialization_input(
            bytes, bytes.size(), kamerton::cryptography::sha256_hex(bytes))),
        config::ConfigurationError);
  }
}

TEST_CASE("Should retain producer configuration when compatible optimizer "
          "state is loaded") {
  // Given: source state and a target changing only continuation-compatible
  // fields.
  const auto source = support::admit_payload(training_text());
  auto target_text = training_text();
  support::replace_once(target_text, "\"learning_rate\":0.009999999776482582",
                        "\"learning_rate\":0.5");
  support::replace_once(target_text, "\"batch_size\":1", "\"batch_size\":2");
  const auto target = support::admit_payload(target_text);
  const auto initialized =
      engine::initialize(source, support::initialization(7U));
  const auto fresh =
      optimizer::create_state(source, initialized.parameter_registry());
  const optimizer::OptimizerStateAndLedger candidate(
      fresh,
      optimizer::NeuronResetGenerationLedger::root(std::string(64U, '1')));
  const auto dump = optimizer::dump_state(
      source, initialized.parameter_registry(), candidate);
  // When: load then dump through the target.
  const auto loaded =
      optimizer::load_state(target, initialized.parameter_registry(),
                            dump.payloads(), dump.descriptor_identity());
  const auto replay =
      optimizer::dump_state(target, initialized.parameter_registry(), loaded);
  // Then: load preserves producer provenance and bytes, while fresh target
  // state uses its own provenance.
  support::expect(loaded.optimizer_state().configuration_sha256() ==
                      source.configuration_sha256(),
                  "load relabeled source configuration");
  support::expect(std::ranges::equal(dump.payloads().descriptor_bytes(),
                                     replay.payloads().descriptor_bytes()),
                  "compatible redump rewrote source descriptor");
  const auto target_fresh =
      optimizer::create_state(target, initialized.parameter_registry());
  support::expect(target_fresh.configuration_sha256() ==
                      target.configuration_sha256(),
                  "target producer retained source configuration");
  auto incompatible = target_text;
  support::replace_once(incompatible, "\"beta_one\":0.8999999761581421",
                        "\"beta_one\":0.5");
  try {
    static_cast<void>(optimizer::load_state(
        support::admit_payload(incompatible), initialized.parameter_registry(),
        dump.payloads(), dump.descriptor_identity()));
    FAIL("changed beta was admitted");
  } catch (const optimizer::OptimizerError &error) {
    support::expect(
        error.code() ==
                optimizer::OptimizerErrorCode::incompatible_configuration &&
            std::string_view(error.what()) ==
                "optimizer_state_compatibility.beta_one differs",
        "first differing compatibility field changed");
  }
}

TEST_CASE("Should reproduce the exact maximal descriptor when retained "
          "compatibility data is parsed") {
  // Given: literal closed maximal compatibility data, independent of the codec
  // implementation.
  constexpr std::string_view compatibility =
      R"({"beta_one":0.0000010000497923101648,"beta_two":0.0000010000497923101648,"bias_correction_freeze_reset_semantics_id":"cohort_bias_correction_freeze_reset_v1","master_dtype":"fp32","model_sha256":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff","optimizer_algorithm_id":"adamw_with_cohort_products_v1","optimizer_state_codec_id":"dynamic_blockwise_q8_moment_tensors_v1","optimizer_state_encoding_id":"optimizer_state_tensorpack_and_ledger_v1","optimizer_variant":"hybrid_blockwise_adamw8bit","parameter_cohort_layout_id":"residual_swiglu_mlp_update_cohorts_v1","parameter_role_assignment_id":"residual_swiglu_mlp_parameter_roles_v1","projection_name":"optimizer_state_compatibility_sha256"})";
  constexpr std::string_view compatibility_sha =
      "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a";
  const auto compatibility_bytes = support::bytes(compatibility);
  const auto projection = config::parse_optimizer_state_compatibility(
      compatibility_bytes, compatibility_sha);
  const std::string digest(64U, 'f');
  const optimizer::detail::OptimizerStateDescriptor descriptor{
      .configuration_sha256 = digest,
      .compatibility = projection,
      .optimizer_variant = config::OptimizerVariant::hybrid_blockwise_adamw8bit,
      .parameter_generation_id = digest,
      .neuron_reset_generation_ledger = config::PayloadIdentity(
          std::numeric_limits<std::uint64_t>::max(), digest),
      .state_tensorpack = config::PayloadIdentity(
          std::numeric_limits<std::uint64_t>::max(), digest)};
  // When: the native encoder and decoder independently consume the retained
  // projection.
  auto encoded = optimizer::detail::encode_descriptor(descriptor);
  const auto decoded = optimizer::detail::decode_descriptor(
      encoded,
      optimizer::PayloadIdentity(
          1404U,
          "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d"));
  // Then: the exact current encoding attains the protected cap; byte 1405 is
  // refused.
  support::expect(compatibility_bytes.size() == 707U &&
                      projection.sha256() == compatibility_sha,
                  "707-byte compatibility KAT changed");
  support::expect(encoded.size() == 1404U &&
                      decoded.compatibility.sha256() == compatibility_sha,
                  "1404-byte descriptor KAT changed");
  encoded.push_back(std::byte{' '});
  support::expect(encoded.size() == 1405U,
                  "adjacent descriptor extent changed");
  try {
    static_cast<void>(optimizer::detail::decode_descriptor(
        encoded, optimizer::detail::payload_identity(encoded)));
    FAIL("oversized descriptor was admitted");
  } catch (const optimizer::OptimizerError &error) {
    support::expect(
        error.code() == optimizer::OptimizerErrorCode::artifact_mismatch &&
            std::string_view(error.what()) ==
                "optimizer-state descriptor did not authenticate",
        "descriptor did not refuse at the authenticated extent boundary");
  }
}
TEST_CASE("Should bind fresh state to ordinary lineage when training "
          "initialization completes") {
  // Given: initialization has no workload and no golden event authority.
  auto text = training_text();
  support::replace_once(text,
                        "\"workload_configuration\":{\"batch_size\":1,\"loss_"
                        "identity\":\"mean_squared_error\"}",
                        "\"workload_configuration\":null");
  const auto configuration = support::admit_payload(text);
  // When: the native runner composes parameter/state payloads, ordinary record,
  // ledger and descriptor.
  const auto output = kamerton::hip::runner::create_initialization_artifacts(
      configuration, support::initialization(29U), "initial.parameters",
      "initial.optimizer");
  // Then: the record's state reference describes the actual output, and the
  // root ledger names that record.
  support::expect(output.optimizer_state.has_value(),
                  "training initialization omitted optimizer state");
  const auto &record = output.initialization_record;
  support::expect(record.initial_state_tensorpack().has_value(),
                  "training record omitted initial optimizer reference");
  if (!record.initial_state_tensorpack().has_value() ||
      !output.optimizer_state.has_value()) {
    throw std::runtime_error("initialization outputs are incomplete");
  }
  const auto &reference = record.initial_state_tensorpack().value();
  const auto &dump = output.optimizer_state.value();
  support::expect(reference.byte_count() ==
                          dump.payloads().state_tensorpack_bytes().size() &&
                      reference.sha256() ==
                          kamerton::cryptography::sha256_hex(
                              dump.payloads().state_tensorpack_bytes()),
                  "initial state reference does not authenticate bytes");
  const auto ledger = optimizer::detail::decode_ledger(
      configuration.model_configuration(),
      dump.payloads().neuron_reset_generation_ledger_bytes(),
      optimizer::detail::payload_identity(
          dump.payloads().neuron_reset_generation_ledger_bytes()));
  support::expect(ledger.entries().empty() &&
                      ledger.initialization_event_identity_sha256() ==
                          record.sha256(),
                  "root ledger lacks ordinary record authority");
}
} // namespace
