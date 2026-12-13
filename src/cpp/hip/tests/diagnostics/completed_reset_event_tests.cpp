#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../diagnostics/source/completed_reset_internal.hpp"
#include "completed_reset_hip_test_support.hpp"
#include "completed_reset_test_support.hpp"

// The completed-reset event proofs (action identity, plan, generation,
// slice inventory and digests, ledger advance and cohort binding), each
// reached through validate_completed_reset on otherwise exact evidence whose
// after-state carries one edited event or ledger, with the exact rule.

namespace diagnostics = kamerton::diagnostics;
namespace hip_support = kamerton::diagnostics::completed_reset_hip_test_support;
namespace support = kamerton::diagnostics::completed_reset_test_support;
namespace common_support = kamerton::diagnostics::test_support;

namespace {
namespace configuration = kamerton::configuration;
using diagnostics::CompletedResetEventSliceSnapshot;
using diagnostics::CompletedResetLedgerEntrySnapshot;

/** The editable parts of one completed reset's ledgers and event. */
struct ResetEvidence final {
  std::vector<CompletedResetLedgerEntrySnapshot> before_entries;
  std::vector<CompletedResetLedgerEntrySnapshot> after_entries;
  std::string before_ledger_identity;
  std::string after_ledger_identity;
  diagnostics::CompletedResetEventFields fields;
  std::vector<CompletedResetEventSliceSnapshot> slices;
};

[[nodiscard]] ResetEvidence
evidence_of(const configuration::AdmittedConfiguration &config) {
  const auto before = support::ledger(config, false);
  const auto after = support::ledger(config, true);
  const auto event =
      support::event(config, before, after, support::Mutation::none);
  const std::string identity = support::initialization(config).sha256();
  return {.before_entries = {},
          .after_entries = {CompletedResetLedgerEntrySnapshot(0U, 0U, 1U)},
          .before_ledger_identity = identity,
          .after_ledger_identity = identity,
          .fields = event.fields(),
          .slices = {event.selected_slices().begin(),
                     event.selected_slices().end()}};
}

[[nodiscard]] diagnostics::CompletedResetStateSnapshot
snapshot(const configuration::AdmittedConfiguration &config, bool after,
         const ResetEvidence &evidence) {
  diagnostics::CompletedResetLedgerSnapshot ledger(
      after ? evidence.after_ledger_identity : evidence.before_ledger_identity,
      after ? evidence.after_entries : evidence.before_entries,
      support::byte_payload({after ? std::byte{0x11} : std::byte{0x10}}));
  std::optional<diagnostics::CompletedResetEventSnapshot> event;
  if (after) {
    event.emplace(evidence.fields, evidence.slices,
                  support::byte_payload({std::byte{0x52}, std::byte{0x45}}));
  }
  return {diagnostics::CompletedResetStateFields{
              std::string(diagnostics::CompletedResetStateSnapshot::schema_id),
              config.configuration_sha256(),
              after ? std::string(support::post_generation_identity)
                    : std::string(common_support::generation_identity),
              std::string(configuration::identifier(
                  config.optimizer_configuration()->optimizer_variant()))},
          support::parameters(config, after, support::Mutation::none),
          support::cohorts(config, after, support::Mutation::none),
          std::move(ledger), std::move(event)};
}

/** The public validator outcome: "receipt", or the refusing rule. */
[[nodiscard]] std::string
receipt_outcome(const configuration::AdmittedConfiguration &config,
                const ResetEvidence &evidence) {
  const support::SnapshotSource before(snapshot(config, false, evidence));
  const support::SnapshotSource after(snapshot(config, true, evidence));
  const support::MaterialReplay material(config);
  const support::RejectingQ8Replay q8;
  try {
    static_cast<void>(diagnostics::validate_completed_reset(
        config, support::initialization(config),
        support::make_reset_plan(config), support::action_identity, before,
        after, material, q8));
  } catch (const diagnostics::DiagnosticError &error) {
    return hip_support::completed_reset_rule_id(error);
  }
  return "receipt";
}

/** The event proofs alone: "admitted", or the refusing rule. */
[[nodiscard]] std::string event_outcome(
    const configuration::AdmittedConfiguration &config,
    const ResetEvidence &evidence,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const diagnostics::DiagnosticResetPlan &plan,
    std::string_view action = support::action_identity) {
  const auto before = snapshot(config, false, evidence);
  const auto after = snapshot(config, true, evidence);
  const support::MaterialReplay material(config);
  const support::RejectingQ8Replay q8;
  const diagnostics::detail::CompletedResetContext context{
      .configuration = config,
      .initialization = initialization,
      .reset_plan = plan,
      .before = before,
      .after = after,
      .reset_event = *after.last_reset_event(),
      .expected_action_identity_sha256 = action,
      .material_replay = material,
      .q8_replay = q8};
  try {
    diagnostics::detail::authenticate_event(context);
  } catch (const diagnostics::DiagnosticError &error) {
    return hip_support::completed_reset_rule_id(error);
  }
  return "admitted";
}

/** The one selected slice with any of its fields replaced. */
struct SliceFields final {
  std::uint64_t block;
  std::uint64_t index;
  std::uint64_t cohort;
  std::uint32_t generation;
  std::string up;
  std::string gate;
  std::string down;
};

[[nodiscard]] std::function<void(ResetEvidence &)>
slice_edit(std::function<void(SliceFields &)> edit) {
  return [edit = std::move(edit)](ResetEvidence &evidence) {
    const auto &slice = evidence.slices.front();
    SliceFields fields{slice.block_number(),
                       slice.intermediate_index(),
                       slice.update_cohort_ordinal(),
                       slice.reset_generation(),
                       slice.up_projection_row_sha256(),
                       slice.gate_projection_row_sha256(),
                       slice.down_projection_column_sha256()};
    edit(fields);
    evidence.slices.front() = CompletedResetEventSliceSnapshot(
        fields.block, fields.index, fields.cohort, fields.generation, fields.up,
        fields.gate, fields.down);
  };
}

[[nodiscard]] std::string not_lowercase(const std::string &digest) {
  return "A" + digest.substr(1U);
}

TEST_CASE("Should refuse a completed reset whose event, slices or ledgers do "
          "not bind the plan, generations and ledger advance when given exact "
          "AdamW32 evidence for one selection of a one-block model with two "
          "intermediate neurons, and single-point edits of it") {
  // Given: exact AdamW32 evidence for one selection of a one-block model
  // with two intermediate neurons, and single-point edits of it.
  const auto config = common_support::diagnostic_configuration(
      1U, 2U, 1U, 1U, 1U, configuration::OptimizerVariant::adamw32);
  const auto initialization = support::initialization(config);
  const auto plan = support::make_reset_plan(config);
  const auto maximum = diagnostics::detail::maximum_reset_generation;
  const auto entry = [](std::uint64_t index, std::uint32_t generation) {
    return CompletedResetLedgerEntrySnapshot(0U, index, generation);
  };
  using EventCase = hip_support::CompletedResetMutationCase<ResetEvidence>;
  using EventFields = diagnostics::CompletedResetEventFields;
  const std::array<EventCase, 32U> cases{{
      {"exact", [](ResetEvidence &) {}, "admitted"},
      {"generation_not_advanced",
       [](ResetEvidence &evidence) {
         evidence.fields.post_parameter_generation_id =
             evidence.fields.pre_parameter_generation_id;
       },
       "event_generation_binding"},
      {"initialization_identity",
       EventCase::set_header_field(&EventFields::initialization_identity_sha256,
                                   std::string(64U, 'a')),
       "event_plan_binding"},
      {"slice_count",
       [](ResetEvidence &evidence) {
         evidence.slices.push_back(evidence.slices.front());
       },
       "event_plan_binding"},
      {"policy_absent",
       EventCase::set_header_field(&EventFields::policy_identity_sha256,
                                   std::nullopt),
       "event_plan_binding"},
      {"policy_other",
       EventCase::set_header_field(&EventFields::policy_identity_sha256,
                                   std::string(64U, 'b')),
       "event_plan_binding"},
      {"parameter_seed",
       EventCase::set_header_field(&EventFields::parameter_seed,
                                   "0x0000000000000124"),
       "event_plan_binding"},
      {"optimizer_variant",
       EventCase::set_header_field(&EventFields::optimizer_variant_id,
                                   "hybrid_blockwise_adamw8bit"),
       "event_plan_binding"},
      {"pre_generation",
       EventCase::set_header_field(&EventFields::pre_parameter_generation_id,
                                   std::string(64U, '8')),
       "event_generation_binding"},
      {"post_generation",
       EventCase::set_header_field(&EventFields::post_parameter_generation_id,
                                   std::string(64U, '7')),
       "event_generation_binding"},
      {"pre_ledger",
       EventCase::set_header_field(&EventFields::pre_ledger_sha256,
                                   std::string(64U, 'a')),
       "event_generation_binding"},
      {"post_ledger",
       EventCase::set_header_field(&EventFields::post_ledger_sha256,
                                   std::string(64U, 'a')),
       "event_generation_binding"},
      {"before_ledger_initialization",
       hip_support::set_field(&ResetEvidence::before_ledger_identity,
                              std::string(64U, 'b')),
       "event_generation_binding"},
      {"after_ledger_initialization",
       hip_support::set_field(&ResetEvidence::after_ledger_identity,
                              std::string(64U, 'b')),
       "event_generation_binding"},
      {"up_digest", slice_edit([](SliceFields &slice) {
         slice.up = not_lowercase(slice.up);
       }),
       "event_slice_digest"},
      {"gate_digest", slice_edit([](SliceFields &slice) {
         slice.gate = not_lowercase(slice.gate);
       }),
       "event_slice_digest"},
      {"down_digest", slice_edit([](SliceFields &slice) {
         slice.down = not_lowercase(slice.down);
       }),
       "event_slice_digest"},
      {"block_out_of_domain",
       slice_edit([](SliceFields &slice) { slice.block = 1U; }),
       "event_slice_inventory"},
      {"index_not_selected",
       slice_edit([](SliceFields &slice) { slice.index = 1U; }),
       "event_slice_inventory"},
      {"index_out_of_domain",
       slice_edit([](SliceFields &slice) { slice.index = 2U; }),
       "event_slice_inventory"},
      {"generation_zero",
       slice_edit([](SliceFields &slice) { slice.generation = 0U; }),
       "event_slice_inventory"},
      {"generation_above_maximum",
       slice_edit([](SliceFields &slice) { slice.generation = maximum + 1U; }),
       "event_slice_inventory"},
      {"prior_generation_at_maximum",
       [&](ResetEvidence &evidence) {
         evidence.before_entries = {entry(0U, maximum)};
         evidence.after_entries = {entry(0U, maximum)};
       },
       "ledger_advance"},
      {"after_ledger_empty",
       [](ResetEvidence &evidence) { evidence.after_entries.clear(); },
       "ledger_advance"},
      {"after_ledger_extra_entry",
       [&](ResetEvidence &evidence) {
         evidence.after_entries = {entry(0U, 1U), entry(1U, 1U)};
       },
       "ledger_advance"},
      {"after_ledger_generation",
       [&](ResetEvidence &evidence) {
         evidence.after_entries = {entry(0U, 2U)};
       },
       "ledger_advance"},
      {"after_ledger_other_coordinate",
       [&](ResetEvidence &evidence) {
         evidence.after_entries = {entry(1U, 1U)};
       },
       "ledger_advance"},
      {"prior_entry_retained",
       [&](ResetEvidence &evidence) {
         evidence.before_entries = {entry(1U, 3U)};
         evidence.after_entries = {entry(0U, 1U), entry(1U, 3U)};
       },
       "admitted"},
      {"prior_entry_changed",
       [&](ResetEvidence &evidence) {
         evidence.before_entries = {entry(1U, 3U)};
         evidence.after_entries = {entry(0U, 1U), entry(1U, 4U)};
       },
       "ledger_advance"},
      {"cohort_ordinal",
       slice_edit([](SliceFields &slice) { slice.cohort = 0U; }),
       "event_cohort_binding"},
      {"slice_generation_not_the_ledger",
       slice_edit([](SliceFields &slice) { slice.generation = 2U; }),
       "event_cohort_binding"},
      {"slice_generation_at_maximum",
       slice_edit([](SliceFields &slice) { slice.generation = maximum; }),
       "event_cohort_binding"},
  }};
  // When: apply each mutation to fresh evidence from the same plan.
  // Then: admission or refusal must match the rule named by that case.
  hip_support::run_completed_reset_mutation_cases<ResetEvidence>(
      cases, [&] { return evidence_of(config); },
      [&](const ResetEvidence &evidence) {
        return event_outcome(config, evidence, initialization, plan);
      },
      hip_support::completed_reset_rule_prefix);
}

TEST_CASE("Should refuse a completed reset authenticated against another "
          "action, initialization or plan when given exact evidence, which the "
          "public validator receipts on the one-neuron model, and inputs that "
          "belong to another reset") {
  // Given: exact evidence, which the public validator receipts on the
  // one-neuron model, and inputs that belong to another reset.
  const auto single = common_support::diagnostic_configuration(
      1U, 1U, 1U, 1U, 1U, configuration::OptimizerVariant::adamw32);
  REQUIRE(receipt_outcome(single, evidence_of(single)) == "receipt");
  const auto config = common_support::diagnostic_configuration(
      1U, 2U, 1U, 1U, 1U, configuration::OptimizerVariant::adamw32);
  const auto other = common_support::diagnostic_configuration(
      2U, 2U, 1U, 1U, 1U, configuration::OptimizerVariant::adamw32);
  const auto evidence = evidence_of(config);
  const auto initialization = support::initialization(config);
  const auto plan = support::make_reset_plan(config);
  // When: event_outcome exercises the stated case inputs.
  // Then: an uppercase expected action, another model's
  // initialization, and another configuration's plan are each refused.
  CHECK(event_outcome(config, evidence, initialization, plan,
                      std::string(64U, 'F')) ==
        "diagnostics.completed_reset.event_action_identity");
  CHECK(event_outcome(config, evidence, support::initialization(other), plan) ==
        "diagnostics.completed_reset.event_plan_binding");
  CHECK(event_outcome(config, evidence, initialization,
                      support::make_reset_plan(other)) ==
        "diagnostics.completed_reset.event_plan_binding");
}

} // namespace
