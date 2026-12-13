// source-exception: rules=SOURCE_MODULE_SIZE; reason=One oracle; owner=Kokkos
// One independent optimizer-state oracle joins FP32 and hybrid q8 updates,
// frozen cohorts, freshness counters and partial-block storage assertions.
// Splitting this fixture would duplicate its shared setup or separate coupled
// authority and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "../../source/backend/device_storage/device_tensor_internal.hpp"
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../source/engine/graph/graph_internal.hpp"
#include "device_port.hpp"
#include "device_program/hybrid_q8.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kokkos_device_test_support.hpp"
#include "optimizer_gradient_test_support.hpp"
#include "optimizer_internal.hpp"
#include "optimizer_test_support.hpp"
#include "transaction_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace support = kamerton::kokkos::backend::test_support;
namespace input_support = kamerton::configuration::test_support;

namespace {

static_assert(!std::copy_constructible<optimizer::OptimizerState>);
static_assert(std::movable<optimizer::OptimizerState>);
static_assert(std::is_same_v<typename backend::DeviceFloatStorage::memory_space,
                             backend::DeviceMemorySpace>);

[[nodiscard]] configuration::OptimizerConfiguration hybrid_q8() {
  return configuration::OptimizerConfiguration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit, 0.01, 0.9,
      0.999, 1.0e-8, 0.1);
}

[[nodiscard]] configuration::ModelConfiguration hybrid_model() {
  return configuration::ModelConfiguration(241, 17, 241, 1, 241, true, 1.0e-6);
}

[[nodiscard]] std::uint32_t payload_word(std::span<const std::byte> payload,
                                         std::size_t index) {
  return kamerton::tensorpack::serialization::decode_little_endian_elements<
             std::uint32_t>(payload.subspan(index * sizeof(std::uint32_t),
                                            sizeof(std::uint32_t)))
      .front();
}

[[nodiscard]] engine::GraphBackwardResult
gradients(engine::InitializedEngine &initialized,
          const opt_support::TrainingBatch &values,
          std::string batch_identity) {
  const engine::GraphForwardResult forward = engine::forward(
      initialized,
      opt_support::view(values.input, std::array<std::uint64_t, 2U>{2U, 2U}),
      batch_identity);
  return engine::backward(
      initialized, forward,
      engine::GraphTarget(opt_support::view(
          values.target, std::array<std::uint64_t, 2U>{2U, 2U})),
      batch_identity);
}

[[nodiscard]] engine::ParameterRegistry
hybrid_parameter_registry(const configuration::ModelConfiguration &graph) {
  std::vector<engine::ParameterRegistryEntry> entries;
  const configuration::ParameterShapePlan plan =
      configuration::plan_parameter_shapes(graph);
  entries.reserve(static_cast<std::size_t>(plan.size()));
  for (const configuration::ParameterShapeDescriptor descriptor : plan) {
    const std::size_t extent =
        static_cast<std::size_t>(descriptor.shape().checked_element_count());
    const float fill =
        descriptor.name().canonical_name() == "output_projection.weight" ? 1.0F
                                                                         : 0.0F;
    const std::vector<float> values(extent, fill);
    entries.push_back(engine::detail::ParameterRegistryBuilder::entry(
        descriptor, support::upload(std::span<const float>(values),
                                    descriptor.name().canonical_name())));
  }
  return engine::detail::ParameterRegistryBuilder::registry(
      std::move(entries),
      engine::ParameterGenerationIdentity(std::string(64U, 'a')));
}

[[nodiscard]] engine::GradientRegistry
hybrid_gradients(const configuration::ModelConfiguration &graph,
                 const engine::ParameterRegistry &parameters,
                 std::span<const float> output_pattern,
                 float final_output_value, std::string batch_identity) {
  return opt_support::make_gradient_registry(
      graph, parameters, ".gradient", std::move(batch_identity),
      [output_pattern, final_output_value](
          const engine::ParameterRegistryEntry &parameter, std::size_t extent) {
        std::vector<float> values(extent, 0.0F);
        if (parameter.canonical_name() == "output_projection.weight") {
          REQUIRE(extent == 4097U);
          REQUIRE(output_pattern.size() == 16U);
          for (std::size_t index = 0U; index + 1U < extent; ++index) {
            values[index] = output_pattern[index % output_pattern.size()];
          }
          values.back() = final_output_value;
        }
        return values;
      });
}

struct UnitAdamWRefusalFixture final {
  engine::InitializedEngine initialized;
  opt_support::TrainingBatch values;
  engine::GraphBackwardResult backward;
  optimizer::OptimizerState state;
  std::optional<engine::GraphForwardResult> outstanding;
  opt_support::LiveOwnershipSnapshot snapshot;

  UnitAdamWRefusalFixture(std::string gradient_batch,
                          std::string cache_batch = {})
      : initialized(engine::initialize(
            input_support::graph_configuration(opt_support::unit_model(), 2),
            input_support::initialization(31U))),
        values(opt_support::default_training_batch("adamw32_test")),
        backward(gradients(initialized, values, std::move(gradient_batch))),
        state(optimizer::create_state(initialized.model_configuration(),
                                      opt_support::adamw32_configuration(),
                                      initialized.parameter_registry())),
        outstanding(
            cache_batch.empty()
                ? std::nullopt
                : std::make_optional(engine::forward(
                      initialized,
                      opt_support::view(values.input,
                                        std::array<std::uint64_t, 2U>{2U, 2U}),
                      std::move(cache_batch)))),
        snapshot(opt_support::capture_live_ownership(initialized, state)) {}

  UnitAdamWRefusalFixture(const UnitAdamWRefusalFixture &) = delete;
  UnitAdamWRefusalFixture &operator=(const UnitAdamWRefusalFixture &) = delete;
  UnitAdamWRefusalFixture(UnitAdamWRefusalFixture &&) = delete;
  UnitAdamWRefusalFixture &operator=(UnitAdamWRefusalFixture &&) = delete;

  void require_step_error(const configuration::ModelConfiguration &model,
                          optimizer::OptimizerFreezeSelection freeze,
                          optimizer::OptimizerErrorCode expected) {
    opt_support::require_optimizer_error(
        [&] {
          static_cast<void>(optimizer::apply_step(
              model, opt_support::adamw32_configuration(),
              initialized.parameter_registry(), backward.gradient_registry(),
              state, std::move(freeze),
              optimizer::test_support::synthetic_transaction()));
        },
        expected);
  }

  void require_live_unchanged() const {
    opt_support::require_live_ownership_unchanged(initialized, state, snapshot);
  }

  void verify_outstanding_backward(std::string cache_batch) {
    REQUIRE(outstanding.has_value());
    CHECK_NOTHROW(static_cast<void>(engine::backward(
        initialized, *outstanding,
        engine::GraphTarget(opt_support::view(
            values.target, std::array<std::uint64_t, 2U>{2U, 2U})),
        std::move(cache_batch))));
  }
};

[[nodiscard]] std::string
host_parameter_fingerprint(const engine::ParameterRegistry &registry) {
  constexpr std::array<std::byte, 1U> separator{std::byte{0}};
  kamerton::cryptography::Sha256 digest;
  for (const engine::ParameterRegistryEntry &entry : registry.entries()) {
    kamerton::cryptography::update_fingerprint_text(digest,
                                                    entry.canonical_name());
    digest.update(separator);
    kamerton::cryptography::update_decimal_dimensions(
        digest, entry.shape().dimensions());
    digest.update(separator);
    kamerton::cryptography::update_binary32_values(
        digest, opt_support::download(entry.view()));
  }
  return digest.finalize_hex();
}

[[nodiscard]] std::vector<std::uint64_t>
expected_cohorts(std::string_view name) {
  if (name == "input_projection.weight") {
    return {0U, 0U, 1U, 1U};
  }
  if (name == "blocks.00000000.normalization_scale") {
    return {2U, 3U};
  }
  if (name == "blocks.00000000.up_projection.weight" ||
      name == "blocks.00000000.gate_projection.weight") {
    return {4U, 4U, 5U, 5U, 6U, 6U};
  }
  if (name == "blocks.00000000.down_projection.weight") {
    return {4U, 5U, 6U, 4U, 5U, 6U};
  }
  if (name == "final_normalization.normalization_scale") {
    return {7U, 8U};
  }
  if (name == "output_projection.weight") {
    return {9U, 9U, 10U, 10U};
  }
  if (name == "output_projection.bias") {
    return {9U, 10U};
  }
  FAIL("unexpected GRAPH-001 parameter name in independent optimizer oracle");
  return {};
}

[[nodiscard]] bool decays(std::string_view name) {
  return name != "output_projection.bias";
}

struct ReferenceResult final {
  opt_support::TensorMap parameters;
  opt_support::TensorMap first_moments;
  opt_support::TensorMap second_moments;
  std::vector<float> first_products;
  std::vector<float> second_products;
};

[[nodiscard]] ReferenceResult
reference_step(const opt_support::TensorMap &parameters,
               const opt_support::TensorMap &gradient,
               const configuration::OptimizerConfiguration &configuration,
               std::span<const std::uint64_t> frozen_cohorts) {
  ReferenceResult result{parameters,
                         {},
                         {},
                         std::vector<float>(11U, 1.0F),
                         std::vector<float>(11U, 1.0F)};
  const auto frozen = [&](std::uint64_t cohort) {
    return std::ranges::find(frozen_cohorts, cohort) != frozen_cohorts.end();
  };
  for (std::uint64_t cohort = 0U; cohort < 11U; ++cohort) {
    if (!frozen(cohort)) {
      result.first_products[static_cast<std::size_t>(cohort)] *=
          configuration.beta_one();
      result.second_products[static_cast<std::size_t>(cohort)] *=
          configuration.beta_two();
    }
  }
  for (const auto &[name, old_values] : parameters) {
    const std::vector<float> &gradients_for_parameter = gradient.at(name);
    const std::vector<std::uint64_t> cohorts = expected_cohorts(name);
    REQUIRE(old_values.size() == gradients_for_parameter.size());
    REQUIRE(old_values.size() == cohorts.size());
    std::vector<float> first(old_values.size(), 0.0F);
    std::vector<float> second(old_values.size(), 0.0F);
    std::vector<float> &next_parameters = result.parameters.at(name);
    const bool apply_decay = decays(name);
    for (std::size_t index = 0U; index < old_values.size(); ++index) {
      const std::uint64_t cohort = cohorts[index];
      if (frozen(cohort)) {
        continue;
      }
      const opt_support::ScalarAdamStep updated =
          opt_support::adamw_scalar_update(
              old_values[index], gradients_for_parameter[index], 0.0F, 0.0F,
              1.0F, 1.0F, configuration, apply_decay);
      first[index] = updated.first_moment;
      second[index] = updated.second_moment;
      next_parameters[index] = updated.parameter;
    }
    result.first_moments.emplace(name, std::move(first));
    result.second_moments.emplace(name, std::move(second));
  }
  return result;
}

TEST_CASE("Should create complete fresh AdamW32 state when HIPSpace parameters "
          "are admitted") {
  // Given: the full nontrivial GRAPH-001 inventory and its resident generation.
  engine::InitializedEngine initialized = engine::initialize(
      input_support::graph_configuration(opt_support::unit_model(), 2),
      input_support::initialization(31U));

  // When: cpp_kokkos creates the selected fp32 state without reading parameters
  // back.
  const optimizer::OptimizerState state = optimizer::create_state(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry());

  // Then: every moment is fresh, distinct, resident, and generation-bound.
  CHECK(state.optimizer_variant() == configuration::OptimizerVariant::adamw32);
  CHECK(state.parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  REQUIRE(state.parameter_states().size() ==
          initialized.parameter_registry().entries().size());
  for (std::size_t index = 0U; index < state.parameter_states().size();
       ++index) {
    const auto &parameter = initialized.parameter_registry().entries()[index];
    const auto &parameter_state = state.parameter_states()[index];
    CHECK(parameter_state.canonical_name() == parameter.canonical_name());
    CHECK(parameter_state.shape() == parameter.shape());
    const std::vector<float> first =
        opt_support::download(parameter_state.first_moment());
    const std::vector<float> second =
        opt_support::download(parameter_state.second_moment());
    CHECK(
        std::ranges::all_of(first, [](float value) { return value == 0.0F; }));
    CHECK(
        std::ranges::all_of(second, [](float value) { return value == 0.0F; }));
    CHECK(parameter_state.first_moment().descriptor().storage_identity() !=
          parameter.view().descriptor().storage_identity());
    CHECK(parameter_state.second_moment().descriptor().storage_identity() !=
          parameter.view().descriptor().storage_identity());
  }
  CHECK(state.cohort_ages().cohort_count() == 11U);
  CHECK(state.cohort_ages().update_count() == 0U);
  CHECK(opt_support::download(state.cohort_ages().first_beta_product()) ==
        std::vector<float>(11U, 1.0F));
  CHECK(opt_support::download(state.cohort_ages().second_beta_product()) ==
        std::vector<float>(11U, 1.0F));

  // The hybrid variant remains fp32 for this below-threshold graph instead of
  // silently assigning q8 storage to a noneligible parameter.
  const optimizer::OptimizerState hybrid =
      optimizer::create_state(initialized.model_configuration(), hybrid_q8(),
                              initialized.parameter_registry());
  CHECK(hybrid.optimizer_variant() ==
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
  CHECK(std::ranges::none_of(
      hybrid.parameter_states(),
      &optimizer::OptimizerParameterState::uses_blockwise_q8));
}

TEST_CASE("Should match an independent AdamW32 update when identical gfx1151 "
          "inputs execute") {
  // Given: one genuine forward/backward gradient set and an independent host
  // implementation that knows the exact cohort partition explicitly.
  engine::InitializedEngine initialized = engine::initialize(
      input_support::graph_configuration(opt_support::unit_model(), 2),
      input_support::initialization(31U));
  const opt_support::TrainingBatch values =
      opt_support::default_training_batch("adamw32_test");
  const engine::GraphBackwardResult backward =
      gradients(initialized, values, "adamw32.batch.active");
  optimizer::OptimizerState state = optimizer::create_state(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry());
  const opt_support::TensorMap before =
      opt_support::parameter_values(initialized.parameter_registry());
  const opt_support::TensorMap gradient =
      opt_support::gradient_values(backward.gradient_registry());
  constexpr std::array<std::uint64_t, 0U> frozen_cohorts{};
  const ReferenceResult expected = reference_step(
      before, gradient, opt_support::adamw32_configuration(), frozen_cohorts);
  const auto old_snapshot =
      opt_support::capture_live_ownership(initialized, state);

  // When: the resident cpp_kokkos route computes one complete private
  // candidate.
  const optimizer::OptimizerStepCandidate candidate = optimizer::apply_step(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), backward.gradient_registry(), state,
      optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());

  // Then: parameters, moments, products, identity, and freshness agree while
  // the optim sibling has not adopted anything into the live engine.
  CHECK(candidate.optimizer_state().parameter_generation_identity() ==
        candidate.parameter_registry().generation_identity());
  CHECK(candidate.optimizer_state().cohort_ages().update_count() == 1U);
  CHECK(candidate.parameter_registry().generation_identity().value() !=
        old_snapshot.generation);
  CHECK(initialized.parameter_generation_identity().value() ==
        old_snapshot.generation);
  CHECK(state.cohort_ages().update_count() == 0U);
  const opt_support::TensorMap actual_parameters =
      opt_support::parameter_values(candidate.parameter_registry());
  for (const auto &[name, expected_values] : expected.parameters) {
    opt_support::require_close(actual_parameters.at(name), expected_values);
  }
  for (const optimizer::OptimizerParameterState &parameter_state :
       candidate.optimizer_state().parameter_states()) {
    opt_support::require_close(
        opt_support::download(parameter_state.first_moment()),
        expected.first_moments.at(parameter_state.canonical_name()));
    opt_support::require_close(
        opt_support::download(parameter_state.second_moment()),
        expected.second_moments.at(parameter_state.canonical_name()));
  }
  opt_support::require_close(
      opt_support::download(
          candidate.optimizer_state().cohort_ages().first_beta_product()),
      expected.first_products);
  opt_support::require_close(
      opt_support::download(
          candidate.optimizer_state().cohort_ages().second_beta_product()),
      expected.second_products);
  opt_support::require_live_ownership_rotated(old_snapshot,
                                              candidate.parameter_registry(),
                                              candidate.optimizer_state());

  // An independent explicit readback computes the unchanged parameter-content
  // fingerprint. Production instead records transaction freshness and does no
  // parameter or optimizer-state download during apply.
  CHECK(host_parameter_fingerprint(candidate.parameter_registry()) !=
        candidate.parameter_registry().generation_identity().value());

#ifdef KOKKOS_ENABLE_HIP
  CHECK(backend::detail::runtime_architecture().starts_with("gfx1151"));
#elifdef KOKKOS_ENABLE_OPENMP
  CHECK(backend::detail::runtime_architecture() == "openmp_cpu");
#endif

  // The old gradients cannot be rebound to the fresh candidate generation.
  opt_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::apply_step(
            initialized.model_configuration(),
            opt_support::adamw32_configuration(),
            candidate.parameter_registry(), backward.gradient_registry(),
            candidate.optimizer_state(),
            optimizer::OptimizerFreezeSelection({}),
            optimizer::test_support::synthetic_transaction()));
      },
      optimizer::OptimizerErrorCode::parameter_generation_mismatch);
}

TEST_CASE("Should derive exact freshness when gradient and request authority "
          "differ") {
  // Given: two numerically identical backward passes carrying different exact
  // batch authorities and one unchanged resident source state.
  engine::InitializedEngine initialized = engine::initialize(
      input_support::graph_configuration(opt_support::unit_model(), 2),
      input_support::initialization(31U));
  const opt_support::TrainingBatch values =
      opt_support::default_training_batch("adamw32_test");
  const engine::GraphBackwardResult first_gradients =
      gradients(initialized, values, "adamw32.authority.first");
  const engine::GraphBackwardResult second_gradients =
      gradients(initialized, values, "adamw32.authority.second");
  const optimizer::OptimizerState state = optimizer::create_state(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry());

  // When: host composition derives private candidates from the exact same,
  // different-gradient and different-optimizer authorities.
  const optimizer::OptimizerStepCandidate first = optimizer::apply_step(
      opt_support::unit_model(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), first_gradients.gradient_registry(),
      state, optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());
  const optimizer::OptimizerStepCandidate repeat = optimizer::apply_step(
      opt_support::unit_model(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), first_gradients.gradient_registry(),
      state, optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());
  const optimizer::OptimizerStepCandidate changed_gradient =
      optimizer::apply_step(opt_support::unit_model(),
                            opt_support::adamw32_configuration(),
                            initialized.parameter_registry(),
                            second_gradients.gradient_registry(), state,
                            optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction());
  const configuration::OptimizerConfiguration changed_optimizer(
      configuration::OptimizerVariant::adamw32, 0.02, 0.9, 0.999, 1.0e-8, 0.1);
  const optimizer::OptimizerStepCandidate changed_optimizer_candidate =
      optimizer::apply_step(opt_support::unit_model(), changed_optimizer,
                            initialized.parameter_registry(),
                            first_gradients.gradient_registry(), state,
                            optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction());
  const auto changed_original_target = optimizer::apply_step(
      opt_support::unit_model(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), first_gradients.gradient_registry(),
      state, optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction(
          "changed_original_target"));
  const auto changed_freeze_authority = optimizer::apply_step(
      opt_support::unit_model(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), first_gradients.gradient_registry(),
      state, optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction(
          "changed_freeze_authority"));

  // Then: repeat execution has one semantic freshness identity while every
  // changed source authority yields another, independent of output addresses.
  const auto &identity = first.parameter_registry().generation_identity();
  CHECK(repeat.parameter_registry().generation_identity() == identity);
  CHECK(changed_gradient.parameter_registry().generation_identity() !=
        identity);
  CHECK(
      changed_optimizer_candidate.parameter_registry().generation_identity() !=
      identity);
  CHECK(changed_original_target.parameter_registry().generation_identity() !=
        identity);
  CHECK(changed_freeze_authority.parameter_registry().generation_identity() !=
        identity);
}

TEST_CASE(
    "Should refuse gradients when another same-shape model produced them") {
  // Given: complete gradients and an outstanding cache produced under one
  // exact model, plus a same-shape model request with different RMS semantics.
  UnitAdamWRefusalFixture fixture("adamw32.model-authority.gradient",
                                  "adamw32.model-authority.cache");
  const configuration::ModelConfiguration changed_rms(2, 2, 3, 1, 2, true,
                                                      2.0e-6);

  // When: optimizer::detail::set_device_port_failure_for_testing exercises the
  // stated case inputs.
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::
          after_first_private_allocation);
  // Then: exact producer-model mismatch refuses during host preflight.
  // The armed adapter failure proves no device allocation or invocation occurs.
  fixture.require_step_error(
      changed_rms, optimizer::OptimizerFreezeSelection({}),
      optimizer::OptimizerErrorCode::invalid_configuration);
  fixture.require_live_unchanged();
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::none);

  // Refusal cannot consume or invalidate the unchanged engine cache.
  fixture.verify_outstanding_backward("adamw32.model-authority.cache");
}

TEST_CASE(
    "Should refuse before allocation when freeze controls exceed the model") {
  // Given: complete gradients, live state, and an outstanding cache from one
  // generation, plus a sorted unique selection outside the model's cohort plan.
  UnitAdamWRefusalFixture fixture("adamw32.batch.frozen.gradient",
                                  "adamw32.batch.frozen.cache");
  // When: optimizer::detail::set_device_port_failure_for_testing exercises the
  // stated case inputs.
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::
          after_first_private_allocation);
  // Then: model-relative admission refuses before allocating or launching.
  // The armed adapter failure distinguishes host preflight from accidental use.
  fixture.require_step_error(
      fixture.initialized.model_configuration(),
      optimizer::OptimizerFreezeSelection({11U}),
      optimizer::OptimizerErrorCode::invalid_freeze_selection);
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::none);

  // Refusal publishes nothing and cannot consume the unchanged engine cache.
  fixture.require_live_unchanged();
  fixture.verify_outstanding_backward("adamw32.batch.frozen.cache");
}

TEST_CASE("Should honor freeze controls when complete and nonuniform cohorts "
          "are selected") {
  // Given: one unchanged resident graph, complete gradients and fresh state.
  auto initialized =
      // When: engine::initialize exercises the stated case inputs.
      engine::initialize(
          input_support::graph_configuration(opt_support::unit_model(), 2),
          input_support::initialization(31U));
  const auto values = opt_support::default_training_batch("adamw32_test");
  const auto backward =
      gradients(initialized, values, "adamw32.freeze.controls");
  const auto state = optimizer::create_state(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry());
  const auto before =
      opt_support::parameter_values(initialized.parameter_registry());
  std::vector<std::uint64_t> all(11U);
  std::iota(all.begin(), all.end(), 0U);
  const auto complete = optimizer::apply_step(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), backward.gradient_registry(), state,
      optimizer::OptimizerFreezeSelection(all),
      optimizer::test_support::synthetic_transaction());
  // Then: frozen numerical payloads remain exact, while semantic update count
  // advances.
  CHECK(opt_support::parameter_values(complete.parameter_registry()) == before);
  CHECK(complete.optimizer_state().cohort_ages().update_count() == 1U);
  CHECK(opt_support::download(
            complete.optimizer_state().cohort_ages().first_beta_product()) ==
        std::vector<float>(11U, 1.0F));
  CHECK(opt_support::download(
            complete.optimizer_state().cohort_ages().second_beta_product()) ==
        std::vector<float>(11U, 1.0F));
  for (const auto &parameter : complete.optimizer_state().parameter_states()) {
    CHECK(opt_support::download(parameter.first_moment()) ==
          std::vector<float>(parameter.shape().checked_element_count(), 0.0F));
    CHECK(opt_support::download(parameter.second_moment()) ==
          std::vector<float>(parameter.shape().checked_element_count(), 0.0F));
  }
  const auto partial = optimizer::apply_step(
      initialized.model_configuration(), opt_support::adamw32_configuration(),
      initialized.parameter_registry(), backward.gradient_registry(), state,
      optimizer::OptimizerFreezeSelection({0U}),
      optimizer::test_support::synthetic_transaction());
  const auto after =
      opt_support::parameter_values(partial.parameter_registry());
  CHECK(after.at("input_projection.weight")[0U] ==
        before.at("input_projection.weight")[0U]);
  CHECK(after.at("input_projection.weight")[1U] ==
        before.at("input_projection.weight")[1U]);
  CHECK(opt_support::download(
            partial.optimizer_state().cohort_ages().first_beta_product())[0U] ==
        1.0F);
  CHECK(opt_support::download(
            partial.optimizer_state().cohort_ages().first_beta_product())[1U] ==
        opt_support::adamw32_configuration().beta_one());
  CHECK(opt_support::parameter_values(initialized.parameter_registry()) ==
        before);
  CHECK(state.cohort_ages().update_count() == 0U);
}

TEST_CASE("Should preserve live state when optimizer validation fails") {
  // Given: a fresh live engine/state and valid complete gradient registry.
  UnitAdamWRefusalFixture fixture("adamw32.batch.failure");

  // When: opt_support::require_optimizer_error exercises the stated case
  // inputs.
  // Then: malformed selections and model-relative overflow refuse.
  opt_support::require_optimizer_error(
      [] { static_cast<void>(optimizer::OptimizerFreezeSelection({2U, 1U})); },
      optimizer::OptimizerErrorCode::invalid_freeze_selection);
  fixture.require_step_error(
      fixture.initialized.model_configuration(),
      optimizer::OptimizerFreezeSelection({11U}),
      optimizer::OptimizerErrorCode::invalid_freeze_selection);
  fixture.require_live_unchanged();

  // A late device non-finite detection may fill private candidate allocations,
  // but it cannot publish any of them into the live engine or optimizer state.
  const engine::GradientRegistryEntry &first_gradient =
      fixture.backward.gradient_registry().entries().front();
  const float infinity = std::numeric_limits<float>::infinity();
  const Kokkos::View<const float *, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      host_infinity(&infinity, 1U);
  const Kokkos::View<float *, backend::DeviceMemorySpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      device_element(
          const_cast<float *>(first_gradient.view().storage().data()), 1U);
  Kokkos::deep_copy(device_element, host_infinity);
  fixture.require_step_error(fixture.initialized.model_configuration(),
                             optimizer::OptimizerFreezeSelection({}),
                             optimizer::OptimizerErrorCode::nonfinite_value);
  fixture.require_live_unchanged();
}

TEST_CASE(
    "Should preserve every live owner when a private device candidate fails") {
  // Given: complete gradients, optimizer state, and an outstanding cache from
  // one unchanged resident generation.
  UnitAdamWRefusalFixture fixture("adamw32.early.gradient",
                                  "adamw32.early.cache");

  // When: optimizer::detail::set_device_port_failure_for_testing exercises the
  // stated case inputs.
  for (const optimizer::detail::DevicePortFailurePoint point :
       {optimizer::detail::DevicePortFailurePoint::
            after_first_private_allocation,
        optimizer::detail::DevicePortFailurePoint::before_completion}) {
    optimizer::detail::set_device_port_failure_for_testing(point);
    // Then: both a failure after the first private allocation and a failure
    // at the completion boundary return no receipt and publish no candidate.
    fixture.require_step_error(fixture.initialized.model_configuration(),
                               optimizer::OptimizerFreezeSelection({}),
                               optimizer::OptimizerErrorCode::runtime_failure);
    fixture.require_live_unchanged();
  }

  // A clean retry still constructs a complete private candidate and leaves the
  // independently retained cache valid because the runner has not adopted it.
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::none);
  CHECK_NOTHROW(static_cast<void>(
      optimizer::apply_step(fixture.initialized.model_configuration(),
                            opt_support::adamw32_configuration(),
                            fixture.initialized.parameter_registry(),
                            fixture.backward.gradient_registry(), fixture.state,
                            optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction())));
  fixture.verify_outstanding_backward("adamw32.early.cache");
}

TEST_CASE("Should authenticate codebooks and tie rules when the q8 device "
          "program executes") {
  // Given: the fixed compiler program materializes both full tables on the
  // When: optimizer::detail::materialize_q8_codebook_for_testing exercises the
  // stated case inputs. selected physical device and applies the nearest-code
  // rule to frozen KATs.
  const std::vector<std::byte> signed_payload =
      optimizer::detail::materialize_q8_codebook_for_testing(
          optimizer::OptimizerMomentKind::first);
  const std::vector<std::byte> unsigned_payload =
      optimizer::detail::materialize_q8_codebook_for_testing(
          optimizer::OptimizerMomentKind::second);

  // Then: complete payload identities and signed endpoints match
  // OPT-STATE-001, not a host reconstruction of the same formula.
  CHECK(opt_support::sha256(signed_payload) ==
        "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c");
  CHECK(opt_support::sha256(unsigned_payload) ==
        "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821");
  CHECK(payload_word(signed_payload, 0U) == 0xbf7e'3333U);
  CHECK(payload_word(signed_payload, 127U) == 0x0000'0000U);
  CHECK(payload_word(signed_payload, 128U) == 0x3513'a3b7U);
  CHECK(payload_word(signed_payload, 255U) == 0x3f80'0000U);
  CHECK(payload_word(unsigned_payload, 0U) == 0x336c'3924U);
  CHECK(payload_word(unsigned_payload, 255U) == 0x3f80'0000U);

  const std::array<float, 4U> nearest_values{
      -0.5F, 0.1F, std::bit_cast<float>(0x8000'0000U), 0.0F};
  const backend::DeviceFloatStorage nearest_input =
      support::upload(nearest_values, "hybrid_q8_nearest_input");
  Kokkos::View<std::uint8_t *, backend::DeviceMemorySpace> nearest_output(
      "hybrid_q8_nearest_output", nearest_values.size());
  const backend::DeviceExecutionSpace execution_space;
  using Range = Kokkos::RangePolicy<backend::DeviceExecutionSpace,
                                    Kokkos::IndexType<std::uint64_t>>;
  Kokkos::parallel_for(
      "hybrid_q8_nearest_kat",
      Range(execution_space, 0U, nearest_values.size()),
      KOKKOS_LAMBDA(const std::uint64_t index) {
        const std::uint8_t kind =
            index == 1U ? std::uint8_t{1U} : std::uint8_t{0U};
        nearest_output(index) = optimizer::device_program::encode_q8_value(
            kind, nearest_input(index), 1.0F);
      });
  execution_space.fence("hybrid q8 nearest-code KAT completion");
  const auto nearest_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, nearest_output);
  CHECK(nearest_host(0U) == 35U);
  CHECK(nearest_host(1U) == 126U);
  CHECK(nearest_host(2U) == 127U);
  CHECK(nearest_host(3U) == 127U);

  // Derived: half the retained code128 word 0x3513a3b7 is exactly 0x3493a3b7.
  // Positive and negative adjacent midpoints select the lower numeric code,
  // 127 and126 respectively; the table has no negative-zero entry.
  const std::array<float, 9U> tie_values{
      1.0F,
      std::bit_cast<float>(0x3493'a3b7U),
      std::bit_cast<float>(0xb493'a3b7U),
      std::bit_cast<float>(0x3513'a3b7U),
      std::bit_cast<float>(0xb513'a3b7U),
      std::bit_cast<float>(0x0000'0001U),
      0.0F,
      std::bit_cast<float>(0x8000'0000U),
      0.0001F,
  };
  constexpr std::array<std::uint8_t, 9U> expected{255U, 127U, 126U, 128U, 126U,
                                                  127U, 127U, 127U, 134U};
  const backend::DeviceFloatStorage tie_input =
      support::upload(tie_values, "hybrid_q8_tie_input");
  Kokkos::View<std::uint8_t *, backend::DeviceMemorySpace> tie_output(
      "hybrid_q8_tie_output", tie_values.size());
  Kokkos::parallel_for(
      "hybrid_q8_tie_kat", Range(execution_space, 0U, tie_values.size()),
      KOKKOS_LAMBDA(const std::uint64_t index) {
        tie_output(index) = optimizer::device_program::encode_q8_value(
            std::uint8_t{0U}, tie_input(index), 1.0F);
      });
  execution_space.fence("hybrid q8 signed-tie KAT completion");
  const auto tie_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, tie_output);
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CAPTURE(index);
    CHECK(tie_host(index) == expected[index]);
  }

  // A raw nonzero that rounds to +0 only during normalization remains subject
  // to the all-table first-minimum rule; it is not an exact raw +0.
  const float underflow_raw = std::bit_cast<float>(0x0000'0001U);
  const float underflow_scale = std::bit_cast<float>(0x7f7f'ffffU);
  Kokkos::View<std::uint8_t, backend::DeviceMemorySpace> underflow_output(
      "hybrid_q8_underflow_output");
  Kokkos::parallel_for(
      "hybrid_q8_underflow_kat", Range(execution_space, 0U, 1U),
      KOKKOS_LAMBDA(const std::uint64_t) {
        underflow_output() = optimizer::device_program::encode_q8_value(
            std::uint8_t{0U}, underflow_raw, underflow_scale);
      });
  execution_space.fence("hybrid q8 normalized-underflow KAT completion");
  const auto underflow_host = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, underflow_output);
  CHECK(underflow_host() == 127U);
}

TEST_CASE(
    "Should select q8 only when matrix shapes meet the admitted threshold") {
  // Given: the three protected threshold extents and an equally large
  // one-dimensional normalization control.
  for (const std::uint64_t extent : {4095U, 4096U, 4097U}) {
    // When: matrix exercises the stated case inputs.
    const configuration::ParameterShapeDescriptor matrix(
        configuration::ParameterName("input_projection.weight"),
        configuration::TensorShape(std::array<std::uint64_t, 2U>{1U, extent}),
        configuration::ParameterKind::matrix_weight,
        configuration::GraphParameterRole::input_projection_weight,
        std::nullopt);
    CAPTURE(extent);
    // Then: the checks verify select q8 only.
    CHECK(optimizer::detail::q8_eligible(
              configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
              matrix) == (extent >= 4096U));
    CHECK_FALSE(optimizer::detail::q8_eligible(
        configuration::OptimizerVariant::adamw32, matrix));
  }
  const configuration::ParameterShapeDescriptor normalization(
      configuration::ParameterName("final_normalization.normalization_scale"),
      configuration::TensorShape(std::array<std::uint64_t, 1U>{4096U}),
      configuration::ParameterKind::normalization_scale,
      configuration::GraphParameterRole::final_normalization_scale,
      std::nullopt);
  CHECK_FALSE(optimizer::detail::q8_eligible(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
      normalization));

  const configuration::ParameterShapePlan graph_plan =
      configuration::plan_parameter_shapes(hybrid_model());
  const auto eligible_count = std::ranges::count_if(
      graph_plan, [](const configuration::ParameterShapeDescriptor &entry) {
        return optimizer::detail::q8_eligible(
            configuration::OptimizerVariant::hybrid_blockwise_adamw8bit, entry);
      });
  CHECK(eligible_count == 5);
}

TEST_CASE("Should match an independent hybrid trajectory when final q8 blocks "
          "are partial") {
  // Given: every GRAPH-001 matrix has one legal final partial block and the
  // canonical independent two-step fixture supplies nonuniform gradients.
  constexpr std::array<float, 16U> first_pattern{
      0.5F, -0.25F, 0.125F, -0.0625F, 0.75F,   -1.0F,    0.03125F, -0.015625F,
      0.0F, -0.0F,  0.3F,   -0.7F,    1.0e-4F, -1.0e-4F, 0.9F,     -0.9F};
  constexpr std::array<float, 16U> second_pattern{
      -0.125F, 0.75F,    -0.5F, 0.25F, -0.875F,  0.625F,  -0.03125F, 0.015625F,
      0.0625F, -0.0625F, -0.2F, 0.4F,  -2.0e-4F, 3.0e-4F, -0.6F,     0.8F};
  // When: hybrid_model exercises the stated case inputs.
  const configuration::ModelConfiguration graph = hybrid_model();
  engine::ParameterRegistry parameters = hybrid_parameter_registry(graph);
  optimizer::OptimizerState hybrid =
      optimizer::create_state(graph, hybrid_q8(), parameters);
  optimizer::OptimizerState adam = optimizer::create_state(
      graph, opt_support::adamw32_configuration(), parameters);

  for (std::size_t index = 0U; index < hybrid.parameter_states().size();
       ++index) {
    const optimizer::OptimizerParameterState &parameter =
        hybrid.parameter_states()[index];
    const bool expected_q8 = optimizer::detail::q8_eligible(
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
        parameters.entries()[index].descriptor());
    // Then: the checks verify match an independent hybrid trajectory.
    CHECK(parameter.uses_blockwise_q8() == expected_q8);
    if (expected_q8) {
      const auto &first = std::get<optimizer::Q8MomentStorage>(
          parameter.first_moment_storage());
      const auto &second = std::get<optimizer::Q8MomentStorage>(
          parameter.second_moment_storage());
      CHECK(first.block_count() == 17U);
      CHECK(second.block_count() == 17U);
      CHECK(opt_support::sha256(
                opt_support::download_bytes(first.moment_code())) ==
            "43895bf0b037244730b845c1f030e974fb957e3a58ae5c5efb9a9b50d167dc11");
      CHECK(opt_support::sha256(
                opt_support::download_bytes(second.moment_code())) ==
            "b587fa297299ce9c602e58292b51379402bf7b1074f6b18679c2fb871c917ca8");
      CHECK(opt_support::float_payload_sha256(first.moment_scale()) ==
            "1751ac12e70e15b4f76c16775cd329ae55973b612521dab2de828a5cdb6c8ab3");
    }
  }

  engine::GradientRegistry first_gradients = hybrid_gradients(
      graph, parameters, first_pattern, -0.333F, "hybrid.q8.first");
  optimizer::detail::reset_device_port_instrumentation_for_testing();
  optimizer::OptimizerStepCandidate first =
      optimizer::apply_step(graph, hybrid_q8(), parameters, first_gradients,
                            hybrid, optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction());
  const optimizer::OptimizerStepCandidate adam_first = optimizer::apply_step(
      graph, opt_support::adamw32_configuration(), parameters, first_gradients,
      adam, optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());
  const auto &first_output =
      *first.parameter_registry().find("output_projection.weight");
  const auto &adam_output =
      *adam_first.parameter_registry().find("output_projection.weight");
  CHECK(opt_support::float_payload_sha256(first_output.view()) ==
        "6248ba233de3c13bf02e5e17a5f6d0591dadc0f23eee4f7e2a7c02b900dd2b55");
  CHECK(opt_support::float_payload_sha256(first_output.view()) ==
        opt_support::float_payload_sha256(adam_output.view()));

  auto [first_parameters, first_state] = std::move(first).release();
  engine::GradientRegistry second_gradients = hybrid_gradients(
      graph, first_parameters, second_pattern, 0.222F, "hybrid.q8.second");
  optimizer::OptimizerStepCandidate second = optimizer::apply_step(
      graph, hybrid_q8(), first_parameters, second_gradients, first_state,
      optimizer::OptimizerFreezeSelection({}),
      optimizer::test_support::synthetic_transaction());
  opt_support::require_transfer_counts(0U, 0U);

  const auto &second_output =
      *second.parameter_registry().find("output_projection.weight");
  CHECK(opt_support::float_payload_sha256(second_output.view()) ==
        "fbc233a6183e2d8efb4ea172232b473e90d32aadc7ca2d1dc4d072e97f5fbfa3");
  const auto &second_output_state = opt_support::require_parameter_state(
      second.optimizer_state(), "output_projection.weight");
  const auto &second_first = std::get<optimizer::Q8MomentStorage>(
      second_output_state.first_moment_storage());
  const auto &second_second = std::get<optimizer::Q8MomentStorage>(
      second_output_state.second_moment_storage());
  CHECK(opt_support::sha256(
            opt_support::download_bytes(second_first.moment_code())) ==
        "766c0f1efca31e59a9e45dc6f082ae51c807aacaae39c7d5d46292e4f1f7c428");
  CHECK(opt_support::float_payload_sha256(second_first.moment_scale()) ==
        "689b6d97289c973d1da4c57752748b216d108442d065fcae6a90ac70253df442");
  CHECK(opt_support::sha256(
            opt_support::download_bytes(second_second.moment_code())) ==
        "acabae5358b99e03ede913fa7967d32313ad53403f448e2c4f58f64ffaa98202");
  CHECK(opt_support::float_payload_sha256(second_second.moment_scale()) ==
        "f809feb34de6f9da1d1f52d9fe1ffb7032290a9d2677420e8763905ccfe948c4");
}

} // namespace
