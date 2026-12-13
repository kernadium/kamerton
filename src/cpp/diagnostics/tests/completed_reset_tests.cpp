#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "completed_reset_q8_test_support.hpp"
#include "completed_reset_test_support.hpp"

namespace diagnostics = kamerton::diagnostics;
namespace support = kamerton::diagnostics::completed_reset_test_support;
namespace common_support = kamerton::diagnostics::test_support;

namespace {

template <typename Operation>
void require_rule(Operation &&operation,
                  diagnostics::CompletedResetValidationRule expected) {
  try {
    operation();
  } catch (const diagnostics::DiagnosticError &error) {
    if (error.code() !=
            diagnostics::DiagnosticErrorCode::completed_reset_validation ||
        error.completed_reset_rule() != expected) {
      throw std::runtime_error(
          "completed-reset validation refused with the wrong rule");
    }
    return;
  }
  throw std::runtime_error("completed-reset validation did not refuse");
}

struct ResetCase final {
  kamerton::configuration::AdmittedConfiguration configuration;
  std::remove_cvref_t<decltype(support::make_reset_plan(configuration))> plan;
  support::SnapshotSource before;
  support::SnapshotSource after;
  support::MaterialReplay material;

  explicit ResetCase(std::uint32_t input_width, std::uint32_t hidden_width,
                     kamerton::configuration::OptimizerVariant variant =
                         kamerton::configuration::OptimizerVariant::adamw32,
                     bool present_after = true,
                     support::Mutation after_mutation = support::Mutation::none)
      : configuration(common_support::diagnostic_configuration(
            input_width, 1U, hidden_width, 1U, 1U, variant)),
        plan(support::make_reset_plan(configuration)),
        before(support::state(configuration, false)),
        after(
            present_after
                ? std::optional<
                      diagnostics::CompletedResetStateSnapshot>{support::state(
                      configuration, true, after_mutation)}
                : std::optional<diagnostics::CompletedResetStateSnapshot>{}),
        material(configuration) {}

  template <typename BeforeSource, typename Q8Replay>
  [[nodiscard]] auto run(const BeforeSource &before_source,
                         const Q8Replay &q8) const {
    return diagnostics::validate_completed_reset(
        configuration, support::initialization(configuration), plan,
        support::action_identity, before_source, after, material, q8);
  }

  template <typename BeforeSource, typename Q8Replay>
  void expect_rule(const BeforeSource &before_source, const Q8Replay &q8,
                   diagnostics::CompletedResetValidationRule expected) const {
    require_rule([&] { static_cast<void>(run(before_source, q8)); }, expected);
  }
};

class GenericCompletedCodeSource final
    : public diagnostics::CompletedResetSnapshotSource {
public:
  [[nodiscard]] std::optional<diagnostics::CompletedResetStateSnapshot>
  capture_authenticated() const override {
    throw diagnostics::DiagnosticError(
        diagnostics::DiagnosticErrorCode::completed_reset_validation,
        "dependency attempted to forge a completed-reset refusal");
  }
};

} // namespace

TEST_CASE("Should publish the frozen rule registry when rule identifiers are "
          "requested") {
  GIVEN("the ordered completed-reset proof obligations") {
    constexpr std::array<std::string_view, 22U> expected{
        "diagnostics.completed_reset.input_authentication",
        "diagnostics.completed_reset.snapshot_authority",
        "diagnostics.completed_reset.snapshot_inventory",
        "diagnostics.completed_reset.snapshot_representation",
        "diagnostics.completed_reset.snapshot_payload",
        "diagnostics.completed_reset.snapshot_finite_domain",
        "diagnostics.completed_reset.ledger_domain",
        "diagnostics.completed_reset.event_action_identity",
        "diagnostics.completed_reset.event_plan_binding",
        "diagnostics.completed_reset.event_generation_binding",
        "diagnostics.completed_reset.event_slice_inventory",
        "diagnostics.completed_reset.event_slice_digest",
        "diagnostics.completed_reset.ledger_advance",
        "diagnostics.completed_reset.event_cohort_binding",
        "diagnostics.completed_reset.material_replay",
        "diagnostics.completed_reset.untouched_parameter",
        "diagnostics.completed_reset.selected_parameter_material",
        "diagnostics.completed_reset.binary32_moment_image",
        "diagnostics.completed_reset.q8_moment_replay",
        "diagnostics.completed_reset.q8_moment_image",
        "diagnostics.completed_reset.cohort_inventory",
        "diagnostics.completed_reset.cohort_values",
    };

    WHEN("each closed-enum value is rendered") {
      THEN("the exact normative identifier and order are retained") {
        for (std::size_t index = 0U; index < expected.size(); ++index) {
          CHECK(diagnostics::identifier(
                    static_cast<diagnostics::CompletedResetValidationRule>(
                        index)) == expected[index]);
        }
      }
    }
  }
}

TEST_CASE(
    "Should issue a receipt when a completed reset satisfies every proof") {
  GIVEN("authenticated pre-state, post-state, event, and independent replay") {
    const ResetCase harness(1U, 1U);
    const support::RejectingQ8Replay q8;

    WHEN("the completed reset is validated without mutating live state") {
      const auto receipt = harness.run(harness.before, q8);

      THEN("the receipt binds generations, event, and one selection") {
        CHECK(receipt.pre_parameter_generation_id() ==
              common_support::generation_identity);
        CHECK(receipt.post_parameter_generation_id() ==
              support::post_generation_identity);
        CHECK(receipt.reset_event_sha256() ==
              support::state(harness.configuration, true)
                  .last_reset_event()
                  ->canonical_payload()
                  .sha256());
        CHECK(receipt.validated_selection_count() == 1U);
        CHECK(harness.before.capture_count() == 1U);
        CHECK(harness.after.capture_count() == 1U);
        CHECK(harness.material.call_count() == 1U);
        CHECK(harness.material.bindings_match());
        CHECK(q8.call_count() == 0U);
      }
    }
  }
}

TEST_CASE("Should reject stale initialization records when completed-reset "
          "replay begins") {
  // Given: four records, each invalidating exactly one plan-binding guard.
  const auto configuration = common_support::diagnostic_configuration(
      1U, 1U, 1U, 1U, 1U, kamerton::configuration::OptimizerVariant::adamw32);
  const auto good = support::initialization(configuration);
  const auto other_model = common_support::diagnostic_configuration(
      2U, 1U, 1U, 1U, 1U, kamerton::configuration::OptimizerVariant::adamw32);
  const auto make_record = [&](const auto &model, const auto &state,
                               std::string generation, std::uint64_t seed) {
    return kamerton::configuration::make_initialization_record(
        model, kamerton::configuration::test_support::initialization(seed),
        good.parameter_tensorpack(), std::move(generation), state);
  };
  const std::array records{make_record(configuration.model_configuration(),
                                       std::nullopt,
                                       good.parameter_generation_id(), 0x123U),
                           make_record(other_model.model_configuration(),
                                       good.initial_state_tensorpack(),
                                       good.parameter_generation_id(), 0x123U),
                           make_record(configuration.model_configuration(),
                                       good.initial_state_tensorpack(),
                                       std::string(64U, 'a'), 0x123U),
                           make_record(configuration.model_configuration(),
                                       good.initial_state_tensorpack(),
                                       good.parameter_generation_id(), 0x124U)};
  const auto plan = support::make_reset_plan(configuration);
  for (std::size_t index = 0U; index < records.size(); ++index) {
    const auto &record = records.at(index);
    const auto &event_identity = index == 2U ? good.sha256() : record.sha256();
    CHECK(record.initial_state_tensorpack().has_value() == (index != 0U));
    CHECK((record.model_sha256() == good.model_sha256()) == (index != 1U));
    CHECK((record.sha256() == event_identity) == (index != 2U));
    CHECK((record.parameter_seed() == good.parameter_seed()) == (index != 3U));
    const support::SnapshotSource before(support::state(
        configuration, false, support::Mutation::none, event_identity));
    const support::SnapshotSource after(support::state(
        configuration, true, support::Mutation::none, event_identity));
    const support::MaterialReplay material(configuration);
    const support::RejectingQ8Replay q8;
    // When: completed-reset validation examines this invalid record.
    require_rule(
        [&] {
          static_cast<void>(diagnostics::validate_completed_reset(
              configuration, record, plan, support::action_identity, before,
              after, material, q8));
        },
        diagnostics::CompletedResetValidationRule::event_plan_binding);
    // Then: refusal precedes either replay; sources expose no mutation API.
    CHECK(before.capture_count() == 1U);
    CHECK(after.capture_count() == 1U);
    CHECK(material.call_count() == 0U);
    CHECK(q8.call_count() == 0U);
  }
}

TEST_CASE(
    "Should refuse before replay when snapshot authority is unavailable") {
  GIVEN(
      "a present before snapshot and an absent authenticated after snapshot") {
    const ResetCase harness(
        1U, 1U, kamerton::configuration::OptimizerVariant::adamw32, false);
    const support::RejectingQ8Replay q8;

    WHEN("completed-reset validation crosses the snapshot boundary") {
      THEN("snapshot authority wins before candidate material is replayed") {
        harness.expect_rule(
            harness.before, q8,
            diagnostics::CompletedResetValidationRule::snapshot_authority);
        CHECK(harness.before.capture_count() == 1U);
        CHECK(harness.after.capture_count() == 1U);
        CHECK(harness.material.call_count() == 0U);
        CHECK(q8.call_count() == 0U);
      }
    }
  }
}

TEST_CASE("Should normalize untyped dependency errors when completed-reset "
          "validation executes") {
  GIVEN("a snapshot dependency that uses the reserved generic error code") {
    const ResetCase harness(1U, 1U);
    const GenericCompletedCodeSource before;
    const support::RejectingQ8Replay q8;

    WHEN("the dependency refusal crosses the validation boundary") {
      THEN("it is normalized to typed input authentication") {
        harness.expect_rule(
            before, q8,
            diagnostics::CompletedResetValidationRule::input_authentication);
        CHECK(harness.material.call_count() == 0U);
        CHECK(q8.call_count() == 0U);
      }
    }
  }
}

TEST_CASE("Should report the first failed proof when authenticated reset "
          "evidence is mutated") {
  // Given: six post-reset evidence mutations spanning each proof obligation.
  constexpr std::array<
      std::pair<support::Mutation, diagnostics::CompletedResetValidationRule>,
      6U>
      cases{{
          {support::Mutation::invalid_parameter_payload,
           diagnostics::CompletedResetValidationRule::snapshot_payload},
          {support::Mutation::wrong_action_identity,
           diagnostics::CompletedResetValidationRule::event_action_identity},
          {support::Mutation::changed_untouched_parameter,
           diagnostics::CompletedResetValidationRule::untouched_parameter},
          {support::Mutation::mismatched_selected_material,
           diagnostics::CompletedResetValidationRule::
               selected_parameter_material},
          {support::Mutation::nonzero_selected_moment,
           diagnostics::CompletedResetValidationRule::binary32_moment_image},
          {support::Mutation::wrong_cohort_value,
           diagnostics::CompletedResetValidationRule::cohort_values},
      }};
  // When: each mutated snapshot crosses completed-reset validation.
  for (const auto &[mutation, rule] : cases) {
    // Then: validation reports the exact first failed proof rule.
    const std::string subcase_name(diagnostics::identifier(rule));
    SUBCASE(subcase_name.c_str()) {
      const support::RejectingQ8Replay q8;
      const ResetCase harness(
          1U, 1U, kamerton::configuration::OptimizerVariant::adamw32, true,
          mutation);
      harness.expect_rule(harness.before, q8, rule);
    }
  }
}

TEST_CASE("Should refuse when independent reset material cannot be replayed") {
  GIVEN("otherwise valid completed-reset evidence and an unavailable replay") {
    ResetCase harness(1U, 1U);
    harness.material.set_available(false);
    const support::RejectingQ8Replay q8;

    WHEN("material authentication requests a live-bound replay") {
      THEN("the material-replay rule refuses before postconditions") {
        harness.expect_rule(
            harness.before, q8,
            diagnostics::CompletedResetValidationRule::material_replay);
        CHECK(harness.material.call_count() == 1U);
        CHECK(harness.material.bindings_match());
        CHECK(q8.call_count() == 0U);
      }
    }
  }
}

TEST_CASE(
    "Should replay q8 moments when a hybrid optimizer snapshot is validated") {
  GIVEN("a hybrid snapshot whose unselected input matrix uses blockwise q8") {
    const ResetCase harness(
        64U, 64U,
        kamerton::configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
    const support::EchoQ8Replay q8;

    WHEN("the completed-reset validator reconstructs both compressed moments") {
      const auto receipt = harness.run(harness.before, q8);

      THEN("both q8 replay requests are bound and the receipt is issued") {
        CHECK(receipt.validated_selection_count() == 1U);
        CHECK(harness.material.call_count() == 1U);
        CHECK(harness.material.bindings_match());
        CHECK(q8.call_count() == 2U);
        CHECK(q8.requests_match());
      }
    }
  }
}

TEST_CASE("Should replay selected q8 moments when compressed reset state is "
          "validated") {
  GIVEN("a hybrid snapshot whose three selected matrices use blockwise q8") {
    const ResetCase harness(
        4096U, 1U,
        kamerton::configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
    const support::SelectedQ8Replay q8;

    WHEN("selected moment elements are independently replayed and re-encoded") {
      const auto receipt = harness.run(harness.before, q8);

      THEN("all selected q8 requests carry the exact selection bitmap") {
        CHECK(receipt.validated_selection_count() == 1U);
        CHECK(q8.call_count() == 10U);
        CHECK(q8.selected_call_count() == 6U);
        CHECK(q8.requests_match());
      }
    }
  }
}

TEST_CASE("Should distinguish selected q8 replay and image failures when the "
          "selected q8 replay or image evidence differs") {
  const ResetCase harness(
      4096U, 1U,
      kamerton::configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);

  GIVEN("a selected q8 replay provider that cannot reconstruct the image") {
    const support::SelectedQ8Replay q8(
        support::SelectedQ8ReplayMode::unavailable);

    WHEN("completed-reset validation reaches the first selected q8 moment") {
      THEN("the replay rule refuses the missing reconstruction") {
        harness.expect_rule(
            harness.before, q8,
            diagnostics::CompletedResetValidationRule::q8_moment_replay);
        CHECK(q8.selected_call_count() == 1U);
        CHECK(q8.requests_match());
      }
    }
  }

  GIVEN(
      "a selected q8 replay provider that returns the stale pre-reset image") {
    const support::SelectedQ8Replay q8(
        support::SelectedQ8ReplayMode::stale_image);

    WHEN("the authenticated replay is compared with post-reset state") {
      THEN("the image rule refuses the stale compressed bytes") {
        harness.expect_rule(
            harness.before, q8,
            diagnostics::CompletedResetValidationRule::q8_moment_image);
        CHECK(q8.selected_call_count() == 1U);
        CHECK(q8.requests_match());
      }
    }
  }
}
