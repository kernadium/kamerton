#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../source/engine/neuron_reset/neuron_reset_material.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/optimizer/reset.hpp"

namespace configuration = kamerton::configuration;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace reset_contract = kamerton::contracts::optimizer_reset;

namespace {
enum class AuthorityMutation : std::uint8_t { ledger_only, state_only };

class MutatingMaterialProvider final
    : public optimizer::OptimizerResetMaterialProvider {
public:
  MutatingMaterialProvider(
      const configuration::AdmittedConfiguration &configuration,
      const engine::InitializedEngine &initialized,
      optimizer::OptimizerState &state,
      optimizer::NeuronResetLedgerState &ledger,
      AuthorityMutation mutation) noexcept
      : configuration_(configuration), initialized_(initialized), state_(state),
        ledger_(ledger), mutation_(mutation) {}

  [[nodiscard]] optimizer::OptimizerResetMaterialResult materialize(
      const optimizer::OptimizerResetMaterialRequest &request) const override {
    auto slices = engine::detail::materialize_neuron_reset_slices(
        configuration_.model_configuration(),
        initialized_.initialization_input(), request.selections);
    if (mutation_ == AuthorityMutation::ledger_only) {
      ledger_ = optimizer::NeuronResetLedgerState::root(std::string(64U, 'c'));
    } else {
      const auto &optimizer = configuration_.optimizer_configuration();
      REQUIRE(optimizer.has_value());
      if (!optimizer.has_value()) {
        throw std::logic_error("reset fixture requires an optimizer");
      }
      state_ = optimizer::create_state(configuration_.model_configuration(),
                                       *optimizer,
                                       initialized_.parameter_registry());
    }
    return {
        .request = request,
        .provider_identity =
            std::string(reset_contract::material_provider_identity),
        .seed_identity = request.parameter_seed_identity,
        .route_identity = std::string(reset_contract::material_route_identity),
        .initialization_lineage_identity_sha256 =
            request.initialization_lineage_identity_sha256,
        .slices = std::move(slices),
    };
  }

private:
  const configuration::AdmittedConfiguration &configuration_;
  const engine::InitializedEngine &initialized_;
  optimizer::OptimizerState &state_;
  optimizer::NeuronResetLedgerState &ledger_;
  AuthorityMutation mutation_;
};
} // namespace

// Rule: readability-function-cognitive-complexity
// Reason: Doctest assertion macros inflate complexity, retain the complete
// callback oracle and every independent negative assertion.
// Owner: CPP Kokkos
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("Should refuse reset material when a provider mutates one source "
          "authority") {
  // Given: each row changes one authority without advancing parameter
  // generation.
  constexpr std::array<std::pair<std::string_view, AuthorityMutation>, 2U> rows{
      {
          {"ledger_only", AuthorityMutation::ledger_only},
          {"state_only", AuthorityMutation::state_only},
      },
  };
  for (const auto &[case_id, mutation] : rows) {
    CAPTURE(case_id);
    const auto configuration = configuration::test_support::admit(
        configuration::test_support::training_text);
    const auto &optimizer = configuration.optimizer_configuration();
    REQUIRE(optimizer.has_value());
    if (!optimizer.has_value()) {
      throw std::logic_error("reset fixture requires an optimizer");
    }
    auto initialized = engine::initialize(
        configuration, configuration::test_support::initialization());
    auto state =
        optimizer::create_state(configuration.model_configuration(), *optimizer,
                                initialized.parameter_registry());
    auto ledger =
        optimizer::NeuronResetLedgerState::root(std::string(64U, 'a'));
    const std::string generation =
        initialized.parameter_generation_identity().value();
    // Rule: performance-unnecessary-copy-initialization
    // Reason: Independent value snapshots distinguish the two callback
    // mutation rows.
    // Owner: CPP Kokkos
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const auto state_identity = state.state_identity();
    // Rule: performance-unnecessary-copy-initialization
    // Reason: Same before/after oracle requires bytes independent of the
    // mutable ledger.
    // Owner: CPP Kokkos
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const std::string ledger_sha256 = ledger.sha256();
    const optimizer::OptimizerResetRequest request(
        {{.block_number = 0U, .intermediate_index = 1U}},
        std::string(64U, 'b'));
    const MutatingMaterialProvider provider(configuration, initialized, state,
                                            ledger, mutation);

    // When: otherwise authentic material returns after the source was replaced.
    bool refused = false;
    try {
      static_cast<void>(optimizer::reset_state(
          configuration, initialized.initialization_input(),
          initialized.parameter_registry(), state, ledger, request, provider));
    } catch (const optimizer::OptimizerError &error) {
      refused = true;
      CHECK(error.code() ==
            optimizer::OptimizerErrorCode::invalid_reset_request);
      CHECK(std::string_view(error.what()) ==
            "reset source authority changed during materialization");
    }

    // Then: neither generation nor the untouched authority can mask the guard.
    CHECK(refused);
    CHECK(initialized.parameter_generation_identity().value() == generation);
    CHECK(state.parameter_generation_identity().value() == generation);
    CHECK((state.state_identity() != state_identity) ==
          (mutation == AuthorityMutation::state_only));
    CHECK((ledger.sha256() != ledger_sha256) ==
          (mutation == AuthorityMutation::ledger_only));
  }
}
