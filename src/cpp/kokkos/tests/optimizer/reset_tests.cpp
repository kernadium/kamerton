// source-exception: rules=SOURCE_MODULE_SIZE; reason=One fixture; owner=Kokkos
// One reset-transaction fixture joins PRNG material, selected cohort ages,
// untouched allocation identity and touched q8 block re-encoding. Splitting
// this fixture would duplicate its shared setup or separate coupled authority
// and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../source/engine/graph/graph_internal.hpp"
#include "../../source/engine/neuron_reset/neuron_reset_material.hpp"
#include "device_port.hpp"
#include "device_program/hybrid_q8.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/optimizer/reset.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/kokkos/runner/training.hpp"
#include "kokkos_device_test_support.hpp"
#include "optimizer_gradient_test_support.hpp"
#include "optimizer_test_support.hpp"
#include "transaction_test_support.hpp"

namespace configuration = kamerton::kokkos::configuration;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace reset_contract = kamerton::contracts::optimizer_reset;
namespace runner = kamerton::kokkos::runner;
namespace input_support = kamerton::configuration::test_support;

namespace {

[[nodiscard]] std::string configured_training_text(
    std::string_view batch_size, std::string_view input_width,
    std::string_view intermediate_width, std::string_view model_width,
    std::string_view output_width, std::string_view optimizer_variant = {}) {
  std::string text(input_support::training_text);
  input_support::replace_once(text, "\"batch_size\":4", batch_size);
  input_support::replace_once(text, "\"block_count\":2", "\"block_count\":1");
  input_support::replace_once(text, "\"input_width\":64", input_width);
  input_support::replace_once(text, "\"intermediate_width\":170",
                              intermediate_width);
  input_support::replace_once(text, "\"model_width\":64", model_width);
  input_support::replace_once(text, "\"output_bias\":false",
                              "\"output_bias\":true");
  input_support::replace_once(text, "\"output_width\":64", output_width);
  if (!optimizer_variant.empty()) {
    input_support::replace_once(text, "\"optimizer_variant\":\"adamw32\"",
                                optimizer_variant);
  }
  return text;
}

[[nodiscard]] std::string tiny_configuration_text() {
  return configured_training_text("\"batch_size\":2", "\"input_width\":2",
                                  "\"intermediate_width\":3",
                                  "\"model_width\":2", "\"output_width\":2");
}

[[nodiscard]] configuration::AdmittedConfiguration tiny_configuration() {
  return input_support::admit(tiny_configuration_text());
}

[[nodiscard]] configuration::AdmittedConfiguration
tiny_foreign_model_configuration() {
  std::string text = tiny_configuration_text();
  input_support::replace_once(text, "\"rms_epsilon\":9.999999974752427e-7",
                              "\"rms_epsilon\":0.000002");
  return input_support::admit(text);
}

[[nodiscard]] configuration::AdmittedConfiguration hybrid_configuration() {
  return input_support::admit(configured_training_text(
      "\"batch_size\":1", "\"input_width\":241", "\"intermediate_width\":241",
      "\"model_width\":17", "\"output_width\":241",
      "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\""));
}

struct InitializedResetState final {
  engine::InitializedEngine initialized;
  optimizer::OptimizerState state;
};

[[nodiscard]] InitializedResetState
initialize_reset_state(const configuration::AdmittedConfiguration &config) {
  REQUIRE(config.optimizer_configuration().has_value());
  engine::InitializedEngine initialized = engine::initialize(
      config, input_support::initialization(
                  config.model_configuration().input_width() == 241
                      ? UINT64_C(0x0123456789abcdef)
                      : 31U));
  optimizer::OptimizerState state = optimizer::create_state(
      initialized.model_configuration(), *config.optimizer_configuration(),
      initialized.parameter_registry());
  return InitializedResetState{std::move(initialized), std::move(state)};
}

struct HostQ8Storage final {
  std::vector<std::byte> codes;
  std::vector<float> scales;
};

[[nodiscard]] bool
selected_q8_element(std::uint64_t index, std::uint64_t matrix_width,
                    std::uint8_t axis,
                    std::span<const std::uint64_t> selected_indices) {
  const std::uint64_t candidate =
      axis == 0U ? index / matrix_width : index % matrix_width;
  return std::ranges::find(selected_indices, candidate) !=
         selected_indices.end();
}

[[nodiscard]] HostQ8Storage
host_reencode_reset_q8_once(optimizer::OptimizerMomentKind kind,
                            HostQ8Storage source, std::uint64_t matrix_width,
                            std::uint8_t axis,
                            std::span<const std::uint64_t> selected_indices) {
  REQUIRE(matrix_width > 0U);
  REQUIRE(axis <= 1U);
  REQUIRE(source.codes.size() > 0U);
  REQUIRE(source.scales.size() == (source.codes.size() + 255U) / 256U);
  REQUIRE(selected_indices.size() > 0U);
  const auto kind_value = static_cast<std::uint8_t>(kind);
  for (std::size_t block = 0U; block < source.scales.size(); ++block) {
    const std::size_t start = block * 256U;
    const std::size_t length =
        std::min(std::size_t{256U}, source.codes.size() - start);
    bool touched = false;
    std::vector<float> logical(length);
    for (std::size_t offset = 0U; offset < length; ++offset) {
      const std::size_t index = start + offset;
      touched =
          touched || selected_q8_element(static_cast<std::uint64_t>(index),
                                         matrix_width, axis, selected_indices);
      logical[offset] =
          source.scales[block] *
          optimizer::device_program::q8_codebook_value(
              kind_value, std::to_integer<std::uint8_t>(source.codes[index]));
    }
    if (!touched) {
      continue;
    }
    std::uint32_t maximum_magnitude = 0U;
    for (std::size_t offset = 0U; offset < length; ++offset) {
      const std::size_t index = start + offset;
      if (selected_q8_element(static_cast<std::uint64_t>(index), matrix_width,
                              axis, selected_indices)) {
        logical[offset] = 0.0F;
      }
      maximum_magnitude = std::max(
          maximum_magnitude,
          std::bit_cast<std::uint32_t>(logical[offset]) & 0x7fff'ffffU);
    }
    const float scale = std::bit_cast<float>(maximum_magnitude);
    source.scales[block] = scale;
    for (std::size_t offset = 0U; offset < length; ++offset) {
      const std::size_t index = start + offset;
      const std::uint8_t code =
          maximum_magnitude == 0U
              ? (kind == optimizer::OptimizerMomentKind::first
                     ? std::uint8_t{127U}
                     : std::uint8_t{0U})
              : optimizer::device_program::encode_q8_value(
                    kind_value, logical[offset], scale);
      source.codes[index] = static_cast<std::byte>(code);
    }
  }
  return source;
}

[[nodiscard]] bool q8_storage_differs(const HostQ8Storage &left,
                                      const HostQ8Storage &right) {
  return left.codes != right.codes || left.scales != right.scales;
}

struct HostQ8MomentPair final {
  HostQ8Storage first;
  HostQ8Storage second;
};

[[nodiscard]] HostQ8MomentPair
download_q8_moment_pair(const optimizer::OptimizerState &state,
                        std::string_view name) {
  const auto &parameter_state =
      opt_support::require_parameter_state(state, name);
  const auto &first_q8 = std::get<optimizer::Q8MomentStorage>(
      parameter_state.first_moment_storage());
  const auto &second_q8 = std::get<optimizer::Q8MomentStorage>(
      parameter_state.second_moment_storage());
  return HostQ8MomentPair{
      .first = {opt_support::download_bytes(first_q8.moment_code()),
                opt_support::download(first_q8.moment_scale())},
      .second = {opt_support::download_bytes(second_q8.moment_code()),
                 opt_support::download(second_q8.moment_scale())}};
}

void require_zero_moment_elements(std::span<const float> first,
                                  std::span<const float> second,
                                  std::size_t first_index,
                                  std::size_t second_index) {
  for (const std::size_t element : {first_index, second_index}) {
    CHECK(std::bit_cast<std::uint32_t>(first[element]) == 0U);
    CHECK(std::bit_cast<std::uint32_t>(second[element]) == 0U);
  }
}

[[nodiscard]] const engine::ParameterRegistryEntry &
parameter(const engine::ParameterRegistry &registry, std::string_view name) {
  const engine::ParameterRegistryEntry *result = registry.find(name);
  REQUIRE(result != nullptr);
  return *result;
}

[[nodiscard]] engine::GradientRegistry
gradients(const configuration::ModelConfiguration &model,
          const engine::ParameterRegistry &parameters, float value) {
  return opt_support::make_gradient_registry(
      model, parameters, ".reset_test_gradient", "reset.test.batch",
      [value](const engine::ParameterRegistryEntry &, std::size_t extent) {
        return std::vector<float>(extent, value);
      });
}

void apply_one(engine::InitializedEngine &initialized,
               optimizer::OptimizerState &state,
               const configuration::OptimizerConfiguration &optimizer) {
  engine::GradientRegistry gradient =
      gradients(initialized.model_configuration(),
                initialized.parameter_registry(), 0.25F);
  optimizer::OptimizerStepCandidate candidate =
      optimizer::apply_step(initialized.model_configuration(), optimizer,
                            initialized.parameter_registry(), gradient, state,
                            optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction());
  static_cast<void>(runner::adopt_optimizer_candidate(initialized, state,
                                                      std::move(candidate)));
}

void apply_adversarial_q8_one(
    engine::InitializedEngine &initialized, optimizer::OptimizerState &state,
    const configuration::OptimizerConfiguration &optimizer) {
  const engine::ParameterRegistry &parameters =
      initialized.parameter_registry();
  engine::GradientRegistry gradient = opt_support::make_gradient_registry(
      initialized.model_configuration(), parameters, ".reset_q8_gradient",
      "reset.q8.adversarial",
      [](const engine::ParameterRegistryEntry &entry, std::size_t extent) {
        std::vector<float> values(extent, 0.25F);
        const bool row_projection =
            entry.canonical_name() == "blocks.00000000.up_projection.weight";
        const bool column_projection =
            entry.canonical_name() == "blocks.00000000.down_projection.weight";
        if (row_projection || column_projection) {
          const std::uint64_t width = entry.shape().dimension(1U);
          for (std::size_t index = 0U; index < values.size(); ++index) {
            const std::uint64_t coordinate =
                row_projection ? static_cast<std::uint64_t>(index) / width
                               : static_cast<std::uint64_t>(index) % width;
            if (coordinate == 1U) {
              values[index] = 1.0F;
            } else if (coordinate == 2U) {
              values[index] = 0.625F;
            } else {
              constexpr std::array<float, 4U> retained{0.4375F, -0.3125F,
                                                       0.21875F, -0.15625F};
              values[index] = retained[index % retained.size()];
            }
          }
        }
        return values;
      });
  optimizer::OptimizerStepCandidate candidate = optimizer::apply_step(
      initialized.model_configuration(), optimizer, parameters, gradient, state,
      optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());
  static_cast<void>(runner::adopt_optimizer_candidate(initialized, state,
                                                      std::move(candidate)));
}

class ExactMaterialProvider final
    : public optimizer::OptimizerResetMaterialProvider {
public:
  ExactMaterialProvider(
      const configuration::ModelConfiguration &model,
      const configuration::AuthenticatedInitializationInput &initialization,
      bool corrupt_route = false) noexcept
      : model_(&model), initialization_(&initialization),
        corrupt_route_(corrupt_route) {}

  [[nodiscard]] optimizer::OptimizerResetMaterialResult materialize(
      const optimizer::OptimizerResetMaterialRequest &request) const override {
    return {
        .request = request,
        .provider_identity =
            std::string(reset_contract::material_provider_identity),
        .seed_identity = request.parameter_seed_identity,
        .route_identity =
            corrupt_route_
                ? "kamerton:prng:wrong"
                : std::string(reset_contract::material_route_identity),
        .initialization_lineage_identity_sha256 =
            request.initialization_lineage_identity_sha256,
        .slices = engine::detail::materialize_neuron_reset_slices(
            *model_, *initialization_, request.selections),
    };
  }

private:
  const configuration::ModelConfiguration *model_;
  const configuration::AuthenticatedInitializationInput *initialization_;
  bool corrupt_route_;
};

template <typename Operation>
void require_training_error(Operation &&operation,
                            runner::TrainingErrorCode expected) {
  opt_support::require_error_code<runner::TrainingError>(
      std::forward<Operation>(operation), expected,
      "cpp_kokkos reset adoption did not return the expected typed refusal");
}

} // namespace

TEST_CASE("Should reset one resident cohort exactly when PRNG reset material "
          "authenticates") {
  // Given: one non-fresh optimizer state, a live forward cache, and a root
  // ledger bound to an initialization event.
  const configuration::AdmittedConfiguration configuration =
      tiny_configuration();
  auto [initialized, state] = initialize_reset_state(configuration);
  apply_one(initialized, state, *configuration.optimizer_configuration());
  optimizer::NeuronResetLedgerState ledger =
      optimizer::NeuronResetLedgerState::root(std::string(64U, 'a'));
  const std::uint64_t update_count = state.cohort_ages().update_count();
  const auto old_snapshot =
      opt_support::capture_live_ownership(initialized, state);
  const std::string pre_ledger_sha256 = ledger.sha256();
  const std::vector<float> old_first_products =
      opt_support::download(state.cohort_ages().first_beta_product());
  const std::vector<float> old_second_products =
      opt_support::download(state.cohort_ages().second_beta_product());
  const opt_support::TrainingBatch batch =
      opt_support::default_training_batch("reset_cache");
  const engine::GraphForwardResult cached = engine::forward(
      initialized,
      opt_support::view(batch.input, std::array<std::uint64_t, 2U>{2U, 2U}),
      "reset.success.cache");
  optimizer::detail::reset_device_port_instrumentation_for_testing();

  // When: the engine-owned exact PRNG material builds a complete private
  // candidate whose event is inspected before runner-owned adoption.
  const optimizer::OptimizerResetRequest request(
      {{.block_number = 0U, .intermediate_index = 1U}}, std::string(64U, 'b'));
  ExactMaterialProvider provider(configuration.model_configuration(),
                                 initialized.initialization_input());
  optimizer::OptimizerResetCandidate candidate = optimizer::reset_state(
      configuration, initialized.initialization_input(),
      initialized.parameter_registry(), state, ledger, request, provider);
  const auto &event = candidate.event();
  CHECK(event.action_identity_sha256 == std::string(64U, 'b'));
  CHECK(event.initialization_event_identity_sha256 == std::string(64U, 'a'));
  CHECK(event.policy_identity_sha256 == std::nullopt);
  CHECK(event.parameter_seed == "0x000000000000001f");
  CHECK(event.optimizer_variant == "adamw32");
  REQUIRE(event.selected_slices.size() == 1U);
  CHECK(event.selected_slices[0U].selection.coordinate.block_number == 0U);
  CHECK(event.selected_slices[0U].selection.coordinate.intermediate_index ==
        1U);
  CHECK(event.selected_slices[0U].selection.update_cohort_ordinal == 5U);
  CHECK(event.selected_slices[0U].selection.neuron_reset_generation == 1U);
  CHECK(event.pre_parameter_generation_id == old_snapshot.generation);
  CHECK(event.pre_generation_ledger_sha256 == pre_ledger_sha256);
  CHECK(event.post_parameter_generation_id ==
        candidate.parameter_registry().generation_identity().value());
  CHECK(event.post_generation_ledger_sha256 ==
        candidate.ledger_state().sha256());
  CHECK(kamerton::cryptography::sha256_hex(candidate.event_payload()) ==
        candidate.event_sha256());
  const runner::OptimizerAdoptionReceipt receipt =
      runner::adopt_optimizer_reset_candidate(initialized, state, ledger,
                                              std::move(candidate));

  // Then: the reset advances only generation/ledger, retains optimizer age,
  // invalidates the prior cache, and crosses no parameter/moment host shuttle.
  opt_support::require_transfer_counts(0U, 4U);
  CHECK(receipt.source_generation() != receipt.result_generation());
  CHECK(receipt.result_generation() ==
        initialized.parameter_generation_identity());
  CHECK(state.parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  CHECK(state.cohort_ages().update_count() == update_count);
  opt_support::require_live_ownership_rotated(
      old_snapshot, initialized.parameter_registry(), state);
  REQUIRE(ledger.ledger().entries.size() == 1U);
  const optimizer::OptimizerResetCoordinate expected_coordinate{
      .block_number = 0U, .intermediate_index = 1U};
  CHECK(ledger.ledger().entries[0U].coordinate == expected_coordinate);
  CHECK(ledger.ledger().entries[0U].neuron_reset_generation == 1U);
  opt_support::require_engine_error(
      [&] {
        static_cast<void>(engine::backward(
            initialized, cached,
            engine::GraphTarget(opt_support::view(
                batch.target, std::array<std::uint64_t, 2U>{2U, 2U})),
            "reset.success.cache"));
      },
      engine::EngineErrorCode::stale_or_missing_activation_cache);

  const std::vector<float> up =
      opt_support::download(parameter(initialized.parameter_registry(),
                                      "blocks.00000000.up_projection.weight")
                                .view());
  const std::vector<float> gate =
      opt_support::download(parameter(initialized.parameter_registry(),
                                      "blocks.00000000.gate_projection.weight")
                                .view());
  const std::vector<float> down =
      opt_support::download(parameter(initialized.parameter_registry(),
                                      "blocks.00000000.down_projection.weight")
                                .view());
  REQUIRE(up.size() == 6U);
  REQUIRE(gate.size() == 6U);
  REQUIRE(down.size() == 6U);
  CHECK(std::bit_cast<std::uint32_t>(up[2U]) == 0xbce9'b4a0U);
  CHECK(std::bit_cast<std::uint32_t>(up[3U]) == 0xbf03'5a89U);
  CHECK(std::bit_cast<std::uint32_t>(gate[2U]) == 0xbf0a'e416U);
  CHECK(std::bit_cast<std::uint32_t>(gate[3U]) == 0xbe21'5119U);
  CHECK(std::bit_cast<std::uint32_t>(down[1U]) == 0x3f95'e25cU);
  CHECK(std::bit_cast<std::uint32_t>(down[4U]) == 0x3dce'ba11U);
  const std::string_view reset_names[]{
      "blocks.00000000.up_projection.weight",
      "blocks.00000000.gate_projection.weight",
      "blocks.00000000.down_projection.weight"};
  for (const std::string_view name : reset_names) {
    const optimizer::OptimizerParameterState &reset_parameter =
        opt_support::require_parameter_state(state, name);
    const std::vector<float> first =
        opt_support::download(reset_parameter.first_moment());
    const std::vector<float> second =
        opt_support::download(reset_parameter.second_moment());
    if (name.ends_with("down_projection.weight")) {
      require_zero_moment_elements(first, second, 1U, 4U);
    } else {
      require_zero_moment_elements(first, second, 2U, 3U);
    }
  }
  const std::vector<float> first_products =
      opt_support::download(state.cohort_ages().first_beta_product());
  const std::vector<float> second_products =
      opt_support::download(state.cohort_ages().second_beta_product());
  REQUIRE(first_products.size() == 11U);
  REQUIRE(second_products.size() == 11U);
  CHECK(std::bit_cast<std::uint32_t>(first_products[5U]) == 0x3f80'0000U);
  CHECK(std::bit_cast<std::uint32_t>(second_products[5U]) == 0x3f80'0000U);
  CHECK(first_products[4U] == old_first_products[4U]);
  CHECK(second_products[4U] == old_second_products[4U]);
}

TEST_CASE("Should preserve live reset state when provider device or stale "
          "authority refuses") {
  // Given: one coherent live state and exact reset material provider.
  const configuration::AdmittedConfiguration configuration =
      tiny_configuration();
  auto [initialized, state] = initialize_reset_state(configuration);
  optimizer::NeuronResetLedgerState ledger =
      optimizer::NeuronResetLedgerState::root(std::string(64U, 'c'));
  const optimizer::OptimizerResetRequest request(
      {{.block_number = 0U, .intermediate_index = 0U}}, std::string(64U, 'd'));
  ExactMaterialProvider corrupt(configuration.model_configuration(),
                                initialized.initialization_input(), true);
  optimizer::detail::reset_device_port_instrumentation_for_testing();

  // When: optimizer::reset_state exercises the stated case inputs.
  // Then: a foreign provider route refuses before device allocation.
  opt_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::reset_state(
            configuration, initialized.initialization_input(),
            initialized.parameter_registry(), state, ledger, request, corrupt));
      },
      optimizer::OptimizerErrorCode::invalid_reset_request);
  opt_support::require_transfer_counts(0U, 0U);

  // Given: an outstanding cache and injected failure at the final adapter
  // completion boundary.
  const opt_support::TrainingBatch batch =
      opt_support::default_training_batch("reset_failure");
  const engine::GraphForwardResult cached = engine::forward(
      initialized,
      opt_support::view(batch.input, std::array<std::uint64_t, 2U>{2U, 2U}),
      "reset.failure.cache");
  const auto snapshot = opt_support::capture_live_ownership(initialized, state);
  const std::string ledger_sha256 = ledger.sha256();

  // When: runner::run_optimizer_reset exercises the stated case inputs.
  const configuration::AdmittedConfiguration wrong_configuration =
      tiny_foreign_model_configuration();
  // Then: a same-shape request from a different model contract refuses
  // before materialization and preserves the current cache and state.
  REQUIRE(wrong_configuration.model_configuration() !=
          configuration.model_configuration());
  require_training_error(
      [&] {
        static_cast<void>(runner::run_optimizer_reset(
            wrong_configuration, initialized, state, ledger, request));
      },
      runner::TrainingErrorCode::invalid_optimizer_candidate);
  opt_support::require_live_ownership_unchanged(initialized, state, snapshot);
  CHECK(ledger.sha256() == ledger_sha256);
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::before_completion);

  // When: runner::run_optimizer_reset exercises the stated case inputs.
  // Then: no partial candidate is adopted and the old cache remains
  // consumable for retry.
  opt_support::require_optimizer_error(
      [&] {
        static_cast<void>(runner::run_optimizer_reset(
            configuration, initialized, state, ledger, request));
      },
      optimizer::OptimizerErrorCode::runtime_failure);
  opt_support::require_live_ownership_unchanged(initialized, state, snapshot);
  CHECK(ledger.sha256() == ledger_sha256);
  CHECK_NOTHROW(static_cast<void>(engine::backward(
      initialized, cached,
      engine::GraphTarget(opt_support::view(
          batch.target, std::array<std::uint64_t, 2U>{2U, 2U})),
      "reset.failure.cache")));

  // Given: two complete private candidates from the same immutable source.
  ExactMaterialProvider exact(configuration.model_configuration(),
                              initialized.initialization_input());
  optimizer::OptimizerResetCandidate accepted = optimizer::reset_state(
      configuration, initialized.initialization_input(),
      initialized.parameter_registry(), state, ledger, request, exact);
  optimizer::OptimizerResetCandidate stale = optimizer::reset_state(
      configuration, initialized.initialization_input(),
      initialized.parameter_registry(), state, ledger, request, exact);
  static_cast<void>(runner::adopt_optimizer_reset_candidate(
      initialized, state, ledger, std::move(accepted)));
  const engine::GraphForwardResult preserved = engine::forward(
      initialized,
      opt_support::view(batch.input, std::array<std::uint64_t, 2U>{2U, 2U}),
      "reset.stale.cache");
  const std::string accepted_generation =
      initialized.parameter_generation_identity().value();

  // When: require_training_error exercises the stated case inputs.
  // Then: the second candidate is stale and refusal preserves the new
  // live state and cache.
  require_training_error(
      [&] {
        static_cast<void>(runner::adopt_optimizer_reset_candidate(
            initialized, state, ledger, std::move(stale)));
      },
      runner::TrainingErrorCode::stale_optimizer_candidate);
  CHECK(initialized.parameter_generation_identity().value() ==
        accepted_generation);
  CHECK_NOTHROW(static_cast<void>(engine::backward(
      initialized, preserved,
      engine::GraphTarget(opt_support::view(
          batch.target, std::array<std::uint64_t, 2U>{2U, 2U})),
      "reset.stale.cache")));
}

TEST_CASE("Should reencode touched hybrid q8 blocks when all selected resets "
          "complete") {
  // Given: nonzero resident q8 moments and two reset rows/columns sharing
  // touched blocks.
  const configuration::AdmittedConfiguration configuration =
      hybrid_configuration();
  auto [initialized, state] = initialize_reset_state(configuration);
  apply_adversarial_q8_one(initialized, state,
                           *configuration.optimizer_configuration());
  optimizer::NeuronResetLedgerState ledger =
      optimizer::NeuronResetLedgerState::root(std::string(64U, 'e'));
  const std::string_view up_name = "blocks.00000000.up_projection.weight";
  const std::string_view down_name = "blocks.00000000.down_projection.weight";
  const auto [old_up_first_storage, old_up_second_storage] =
      download_q8_moment_pair(state, up_name);
  const auto [old_down_first_storage, old_down_second_storage] =
      download_q8_moment_pair(state, down_name);
  constexpr std::array<std::uint64_t, 2U> both_indices{1U, 2U};
  constexpr std::array<std::uint64_t, 1U> first_index{1U};
  constexpr std::array<std::uint64_t, 1U> second_index{2U};
  const HostQ8Storage expected_up_first =
      host_reencode_reset_q8_once(optimizer::OptimizerMomentKind::first,
                                  old_up_first_storage, 17U, 0U, both_indices);
  const HostQ8Storage expected_up_second =
      host_reencode_reset_q8_once(optimizer::OptimizerMomentKind::second,
                                  old_up_second_storage, 17U, 0U, both_indices);
  const HostQ8Storage expected_down_first = host_reencode_reset_q8_once(
      optimizer::OptimizerMomentKind::first, old_down_first_storage, 241U, 1U,
      both_indices);
  const HostQ8Storage expected_down_second = host_reencode_reset_q8_once(
      optimizer::OptimizerMomentKind::second, old_down_second_storage, 241U, 1U,
      both_indices);
  const HostQ8Storage sequential_up_first = host_reencode_reset_q8_once(
      optimizer::OptimizerMomentKind::first,
      host_reencode_reset_q8_once(optimizer::OptimizerMomentKind::first,
                                  old_up_first_storage, 17U, 0U, first_index),
      17U, 0U, second_index);
  const HostQ8Storage sequential_up_second = host_reencode_reset_q8_once(
      optimizer::OptimizerMomentKind::second,
      host_reencode_reset_q8_once(optimizer::OptimizerMomentKind::second,
                                  old_up_second_storage, 17U, 0U, first_index),
      17U, 0U, second_index);
  const HostQ8Storage sequential_down_first = host_reencode_reset_q8_once(
      optimizer::OptimizerMomentKind::first,
      host_reencode_reset_q8_once(optimizer::OptimizerMomentKind::first,
                                  old_down_first_storage, 241U, 1U,
                                  first_index),
      241U, 1U, second_index);
  const HostQ8Storage sequential_down_second = host_reencode_reset_q8_once(
      optimizer::OptimizerMomentKind::second,
      host_reencode_reset_q8_once(optimizer::OptimizerMomentKind::second,
                                  old_down_second_storage, 241U, 1U,
                                  first_index),
      241U, 1U, second_index);
  REQUIRE(q8_storage_differs(expected_up_first, sequential_up_first));
  REQUIRE(q8_storage_differs(expected_up_second, sequential_up_second));
  REQUIRE(q8_storage_differs(expected_down_first, sequential_down_first));
  REQUIRE(q8_storage_differs(expected_down_second, sequential_down_second));
  const std::uint64_t update_count = state.cohort_ages().update_count();
  const opt_support::LiveOwnershipSnapshot old_snapshot =
      opt_support::capture_live_ownership(initialized, state);
  optimizer::detail::reset_device_port_instrumentation_for_testing();

  // When: both distinct intermediate coordinates reset atomically.
  static_cast<void>(runner::run_optimizer_reset(
      configuration, initialized, state, ledger,
      optimizer::OptimizerResetRequest(
          {{.block_number = 0U, .intermediate_index = 1U},
           {.block_number = 0U, .intermediate_index = 2U}},
          std::string(64U, 'f'))));

  // Then: only explicit material/control uploads crossed the host boundary;
  // every selected logical moment is exact zero and an untouched q8 block is
  // byte-identical.
  opt_support::require_transfer_counts(0U, 10U);
  CHECK(state.cohort_ages().update_count() == update_count);
  opt_support::require_live_ownership_rotated(
      old_snapshot, initialized.parameter_registry(), state);
  REQUIRE(ledger.ledger().entries.size() == 2U);
  const auto [next_up_first_storage, next_up_second_storage] =
      download_q8_moment_pair(state, up_name);
  const auto [next_down_first_storage, next_down_second_storage] =
      download_q8_moment_pair(state, down_name);
  CHECK(next_up_first_storage.codes == expected_up_first.codes);
  CHECK(next_up_first_storage.scales == expected_up_first.scales);
  CHECK(next_up_second_storage.codes == expected_up_second.codes);
  CHECK(next_up_second_storage.scales == expected_up_second.scales);
  CHECK(next_down_first_storage.codes == expected_down_first.codes);
  CHECK(next_down_first_storage.scales == expected_down_first.scales);
  CHECK(next_down_second_storage.codes == expected_down_second.codes);
  CHECK(next_down_second_storage.scales == expected_down_second.scales);
  for (std::size_t index = 17U; index < 51U; ++index) {
    CHECK(std::to_integer<std::uint8_t>(next_up_first_storage.codes[index]) ==
          127U);
    CHECK(std::to_integer<std::uint8_t>(next_up_second_storage.codes[index]) ==
          0U);
  }
  for (std::size_t row = 0U; row < 17U; ++row) {
    for (const std::size_t column : {std::size_t{1U}, std::size_t{2U}}) {
      const std::size_t index = (row * 241U) + column;
      CHECK(std::to_integer<std::uint8_t>(
                next_down_first_storage.codes[index]) == 127U);
      CHECK(std::to_integer<std::uint8_t>(
                next_down_second_storage.codes[index]) == 0U);
    }
  }
  REQUIRE(old_up_first_storage.scales.size() == 17U);
  REQUIRE(old_down_first_storage.scales.size() == 17U);
  CHECK(next_up_first_storage.scales[16U] == old_up_first_storage.scales[16U]);
  CHECK(next_down_first_storage.scales[16U] ==
        old_down_first_storage.scales[16U]);
  CHECK(next_up_first_storage.codes[4096U] ==
        old_up_first_storage.codes[4096U]);
  CHECK(next_down_first_storage.codes[4096U] ==
        old_down_first_storage.codes[4096U]);
  const std::vector<float> products =
      opt_support::download(state.cohort_ages().first_beta_product());
  CHECK(std::bit_cast<std::uint32_t>(products[35U]) == 0x3f80'0000U);
  CHECK(std::bit_cast<std::uint32_t>(products[36U]) == 0x3f80'0000U);
}
