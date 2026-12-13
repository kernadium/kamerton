#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <ranges>
#include <string>

#include "../../../../test/current_configuration_test_support.hpp"
#include "../../../source/runner/training/training_request.hpp"
#include "../../backend/kokkos_device_test_support.hpp"
#include "../../optimizer/transaction_test_support.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace configuration = kamerton::kokkos::configuration;
namespace input_support = kamerton::configuration::test_support;
namespace protocol = kamerton::contracts::protocol;
namespace backend = kamerton::kokkos::backend;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace runner = kamerton::kokkos::runner;
namespace tensorpack = kamerton::kokkos::tensorpack;
namespace support = backend::test_support;
namespace wire = kamerton::tensorpack::serialization;

namespace {
configuration::AdmittedConfiguration
configuration_for(configuration::NumericDataType mode,
                  configuration::OptimizerVariant variant) {
  return opt_support::training_configuration(
      configuration::ModelConfiguration(1, 1, 1, 1, 1, true, 1.0e-6), mode, 1,
      variant);
}

protocol::ContentIdentity operand_identity(std::string role, float value) {
  std::vector<std::byte> payload(sizeof(float));
  std::size_t offset = 0U;
  wire::write_unsigned(payload, offset, std::bit_cast<std::uint32_t>(value),
                       sizeof(float));
  const std::array records{tensorpack::TensorRecord(
      role, kamerton::contracts::ElementDataType::binary32, {1U, 1U},
      std::move(payload))};
  const auto bytes = tensorpack::write_tensor_pack(
      records, {.maximum_file_bytes = 1024U,
                .maximum_tensor_count = 1U,
                .maximum_total_payload_bytes = 4U});
  return {std::move(role), "kamerton:tensorpack:1.0",
          "application/vnd.kamerton.tensorpack.v1",
          std::to_string(bytes.size()), tensorpack::hash_tensor_pack(bytes)};
}

backend::DeviceTensorView
scalar_view(const backend::DeviceFloatStorage &owner) {
  return support::matrix_view(owner, 1U, 1U);
}

optimizer::OptimizerTransactionIdentity
transaction(const configuration::AdmittedConfiguration &configuration,
            bool train_role) {
  auto input = operand_identity("input", 0.75F);
  auto target = operand_identity("target", -0.25F);
  if (train_role) {
    input.name = "step_00000000_input";
    target.name = "step_00000000_target";
  }
  constexpr std::string_view freeze = R"({"frozen_cohort_ordinals":["0"]})";
  const auto bytes = input_support::bytes(freeze);
  return runner::detail::transaction_identity(
      configuration, std::move(input), std::move(target),
      {"freeze_selection", std::string(protocol::engine_protocol_contract_id),
       "application/json", std::to_string(bytes.size()),
       kamerton::cryptography::sha256_hex(bytes)});
}

void require_same_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &left,
    const optimizer::OptimizerState &left_optimizer,
    const engine::InitializedEngine &right,
    const optimizer::OptimizerState &right_optimizer) {
  CHECK(left.parameter_generation_identity() ==
        right.parameter_generation_identity());
  const auto left_parameters = engine::dump_state(left);
  const auto right_parameters = engine::dump_state(right);
  CHECK(std::ranges::equal(left_parameters.bytes(), right_parameters.bytes()));
  const auto left_state = optimizer::dump_state(
      configuration, left.parameter_registry(), left_optimizer);
  const auto right_state = optimizer::dump_state(
      configuration, right.parameter_registry(), right_optimizer);
  CHECK(std::ranges::equal(left_state.bytes(), right_state.bytes()));
  CHECK(left_optimizer.cohort_ages().update_count() == 1U);
  CHECK(right_optimizer.cohort_ages().update_count() == 1U);
}

void require_phase_equivalence(configuration::NumericDataType mode,
                               configuration::OptimizerVariant variant) {
  const auto configuration = configuration_for(mode, variant);
  const auto &optimizer = *configuration.optimizer_configuration();
  auto isolated =
      engine::initialize(configuration, input_support::initialization(0U));
  auto monolithic =
      engine::initialize(configuration, input_support::initialization(0U));
  auto ordered_source =
      engine::initialize(configuration, input_support::initialization(0U));
  auto isolated_state =
      optimizer::create_state(configuration.model_configuration(), optimizer,
                              isolated.parameter_registry());
  auto monolithic_state =
      optimizer::create_state(configuration.model_configuration(), optimizer,
                              monolithic.parameter_registry());
  auto ordered_state =
      optimizer::create_state(configuration.model_configuration(), optimizer,
                              ordered_source.parameter_registry());
  const auto input = support::upload(std::array{0.75F}, "transaction.input");
  const auto target = support::upload(std::array{-0.25F}, "transaction.target");
  const auto input_view = scalar_view(input);
  const engine::GraphTarget target_view(scalar_view(target));
  const auto batch = operand_identity("input", 0.75F).sha256;
  const optimizer::OptimizerFreezeSelection freeze({0U});
  const auto identity = transaction(configuration, false);
  const auto forward = engine::forward(isolated, input_view, batch);
  const auto backward = engine::backward(isolated, forward, target_view, batch);
  auto candidate = optimizer::apply_step(
      configuration.model_configuration(), optimizer,
      isolated.parameter_registry(), backward.gradient_registry(),
      isolated_state, freeze, identity);
  static_cast<void>(runner::adopt_optimizer_candidate(isolated, isolated_state,
                                                      std::move(candidate)));
  static_cast<void>(
      runner::run_training_step(monolithic, input_view, target_view, batch,
                                monolithic_state, optimizer, freeze, identity));
  const std::array batches{runner::TrainingBatch{
      input_view, target_view, batch, transaction(configuration, true)}};
  const auto ordered = runner::run_training(configuration, ordered_source,
                                            ordered_state, batches, freeze);
  require_same_state(configuration, isolated, isolated_state, monolithic,
                     monolithic_state);
  require_same_state(configuration, isolated, isolated_state, ordered.engine(),
                     ordered.optimizer_state());
}

TEST_CASE("Should compose isolated and monolithic training identically when "
          "mode and optimizer agree") {
  // Given: original authenticated-content projections and a nonempty freeze.
  // When: each native doctest subcase executes all three phase compositions.
  for (const auto &entry :
       kamerton::configuration::test_support::numeric_optimizer_cases()) {
    SUBCASE(std::string(entry.label).c_str()) {
      // Then: generations and parameter/state bytes agree, not process proof.
      require_phase_equivalence(entry.mode, entry.variant);
    }
  }
}
} // namespace
