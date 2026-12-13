// One fixture; owner=HIP
// One completed-reset snapshot fixture joins parameter inventory, moment and
// cohort authority mutations with exact selected-row and column masks.
// Splitting this fixture would duplicate its shared setup or separate coupled
// authority and exact-store assertions.
#include "../engine/engine_test_support.hpp"
#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../diagnostics/source/completed_reset_internal.hpp"
#include "completed_reset_hip_test_support.hpp"
#include "completed_reset_test_support.hpp"

// The completed-reset snapshot proofs (authority, inventory, representation,
// payload, finite domain, cohort products and ledger domain) and the
// selected-element primitives, each reached with the exact rule on an
// otherwise exact before-state snapshot.

namespace diagnostics = kamerton::diagnostics;
namespace hip_support = kamerton::diagnostics::completed_reset_hip_test_support;
namespace support = kamerton::diagnostics::completed_reset_test_support;
namespace common_support = kamerton::diagnostics::test_support;

namespace {
namespace configuration = kamerton::configuration;
namespace detail = kamerton::diagnostics::detail;
using diagnostics::CompletedResetLedgerEntrySnapshot;
using diagnostics::CompletedResetMomentSnapshot;
using diagnostics::CompletedResetParameterSnapshot;

/** Every part of one snapshot, editable before it is assembled. */
struct SnapshotParts final {
  diagnostics::CompletedResetStateFields fields;
  std::vector<CompletedResetParameterSnapshot> parameters;
  std::vector<std::uint32_t> first_products;
  std::vector<std::uint32_t> second_products;
  std::string ledger_identity;
  std::vector<CompletedResetLedgerEntrySnapshot> entries;
  std::string ledger_digest;
};

[[nodiscard]] std::vector<std::uint32_t>
bits_of(const diagnostics::CompletedResetBinary32Payload &payload) {
  return {payload.bits().begin(), payload.bits().end()};
}

[[nodiscard]] SnapshotParts
parts_of(const configuration::AdmittedConfiguration &config) {
  const auto cohorts = support::cohorts(config, false, support::Mutation::none);
  return {
      .fields = {std::string(
                     diagnostics::CompletedResetStateSnapshot::schema_id),
                 config.configuration_sha256(),
                 std::string(common_support::generation_identity),
                 std::string(configuration::identifier(
                     config.optimizer_configuration()->optimizer_variant()))},
      .parameters = support::parameters(config, false, support::Mutation::none),
      .first_products = bits_of(cohorts.first_beta_product()),
      .second_products = bits_of(cohorts.second_beta_product()),
      .ledger_identity = support::initialization(config).sha256(),
      .entries = {},
      .ledger_digest = support::byte_payload({std::byte{0x10}}).sha256()};
}

[[nodiscard]] diagnostics::CompletedResetStateSnapshot
snapshot_of(SnapshotParts parts) {
  return {std::move(parts.fields), std::move(parts.parameters),
          diagnostics::CompletedResetCohortSnapshot(
              support::binary32(std::move(parts.first_products)),
              support::binary32(std::move(parts.second_products)), 7U),
          diagnostics::CompletedResetLedgerSnapshot(
              std::move(parts.ledger_identity), std::move(parts.entries),
              diagnostics::CompletedResetBytePayload(
                  {std::byte{0x10}}, std::move(parts.ledger_digest))),
          std::nullopt};
}

[[nodiscard]] std::string rule_of(const std::function<void()> &operation) {
  try {
    operation();
  } catch (const diagnostics::DiagnosticError &error) {
    return hip_support::completed_reset_rule_id(error);
  }
  return "admitted";
}

[[nodiscard]] std::string
snapshot_outcome(const configuration::AdmittedConfiguration &config,
                 const SnapshotParts &parts) {
  const auto plan =
      configuration::plan_parameter_shapes(config.model_configuration());
  const auto snapshot = snapshot_of(parts);
  return rule_of(
      [&] { detail::authenticate_snapshot(config, plan, snapshot); });
}

/** The parameter snapshot at `index` with any of its members replaced. */
struct ParameterMembers final {
  std::string name;
  std::vector<std::uint64_t> dimensions;
  std::vector<std::uint32_t> parameter;
  CompletedResetMomentSnapshot first;
  CompletedResetMomentSnapshot second;
};

[[nodiscard]] std::function<void(SnapshotParts &)>
parameter_edit(std::size_t index,
               std::function<void(ParameterMembers &)> edit) {
  return [index, edit = std::move(edit)](SnapshotParts &parts) {
    const auto &current = parts.parameters.at(index);
    ParameterMembers members{
        current.canonical_name(),
        {current.dimensions().begin(), current.dimensions().end()},
        bits_of(current.parameter()),
        current.first_moment(),
        current.second_moment()};
    edit(members);
    parts.parameters.at(index) = CompletedResetParameterSnapshot(
        std::move(members.name), std::move(members.dimensions),
        support::binary32(std::move(members.parameter)),
        std::move(members.first), std::move(members.second));
  };
}

[[nodiscard]] std::function<void(SnapshotParts &)>
first_moment_edit(std::function<CompletedResetMomentSnapshot(
                      const CompletedResetMomentSnapshot &)> edit) {
  return parameter_edit(0U,
                        [edit = std::move(edit)](ParameterMembers &members) {
                          members.first = edit(members.first);
                        });
}

using SnapshotCase = hip_support::CompletedResetMutationCase<SnapshotParts>;

void check_cases(const configuration::AdmittedConfiguration &config,
                 std::span<const SnapshotCase> cases) {
  hip_support::run_completed_reset_mutation_cases<SnapshotParts>(
      cases, [&] { return parts_of(config); },
      [&](const SnapshotParts &parts) {
        return snapshot_outcome(config, parts);
      },
      hip_support::completed_reset_rule_prefix);
}

TEST_CASE("Should refuse a binary32 snapshot whose authority, inventory, "
          "representation, payload, domain or ledger is not exact when given "
          "the exact before-state of a one-block, two-neuron AdamW32 model and "
          "single-point edits of it") {
  // Given: the exact before-state of a one-block, two-neuron AdamW32 model
  // and single-point edits of it.
  const auto config = common_support::diagnostic_configuration(
      1U, 2U, 1U, 1U, 1U, configuration::OptimizerVariant::adamw32);
  const auto maximum = detail::maximum_reset_generation;
  const auto binary32 = [](std::vector<std::uint32_t> bits) {
    return support::binary32(std::move(bits));
  };
  const auto with_bits = [](const CompletedResetMomentSnapshot &moment,
                            std::uint32_t word) {
    auto bits = bits_of(*moment.binary32());
    bits.front() = word;
    return support::binary32_moment(std::move(bits));
  };
  const auto product = [](bool first, std::uint32_t word) {
    return [first, word](SnapshotParts &parts) {
      (first ? parts.first_products : parts.second_products).front() = word;
    };
  };
  const auto ledger =
      [](std::vector<CompletedResetLedgerEntrySnapshot> entries) {
        return [entries = std::move(entries)](SnapshotParts &parts) {
          parts.entries = entries;
        };
      };
  const auto entry = [](std::uint64_t block, std::uint64_t index,
                        std::uint32_t generation) {
    return CompletedResetLedgerEntrySnapshot(block, index, generation);
  };
  using StateFields = diagnostics::CompletedResetStateFields;
  const std::array<SnapshotCase, 35U> cases{{
      {"exact", [](SnapshotParts &) {}, "admitted"},
      {"schema",
       SnapshotCase::set_header_field(&StateFields::schema_id, "other"),
       "snapshot_authority"},
      {"configuration",
       SnapshotCase::set_header_field(&StateFields::configuration_sha256,
                                      std::string(64U, 'a')),
       "snapshot_authority"},
      {"optimizer_variant",
       SnapshotCase::set_header_field(&StateFields::optimizer_variant_id,
                                      "hybrid_blockwise_adamw8bit"),
       "snapshot_authority"},
      {"generation_not_lowercase",
       SnapshotCase::set_header_field(&StateFields::parameter_generation_id,
                                      std::string(64U, 'A')),
       "snapshot_authority"},
      {"parameter_missing",
       [](SnapshotParts &parts) { parts.parameters.pop_back(); },
       "snapshot_authority"},
      {"parameter_renamed",
       parameter_edit(
           0U, [](ParameterMembers &members) { members.name = "other"; }),
       "snapshot_inventory"},
      {"parameter_dimensions",
       parameter_edit(
           0U,
           [](ParameterMembers &members) { members.dimensions.push_back(1U); }),
       "snapshot_inventory"},
      {"parameter_count",
       parameter_edit(0U,
                      [](ParameterMembers &members) {
                        members.parameter.push_back(0x3f80'0000U);
                      }),
       "snapshot_payload"},
      {"parameter_nonfinite",
       parameter_edit(0U,
                      [](ParameterMembers &members) {
                        members.parameter.front() = 0x7fc0'0000U;
                      }),
       "snapshot_finite_domain"},
      {"moment_representation",
       first_moment_edit([](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot("blockwise_q8", moment.binary32(),
                                             std::nullopt, std::nullopt);
       }),
       "snapshot_representation"},
      {"binary32_moment_with_codes",
       first_moment_edit([](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot(
             "binary32", moment.binary32(),
             support::byte_payload({std::byte{0x01}}), std::nullopt);
       }),
       "snapshot_representation"},
      {"binary32_moment_with_scales",
       first_moment_edit([&](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot("binary32", moment.binary32(),
                                             std::nullopt,
                                             binary32({0x3f80'0000U}));
       }),
       "snapshot_representation"},
      {"binary32_moment_absent",
       first_moment_edit([](const CompletedResetMomentSnapshot &) {
         return CompletedResetMomentSnapshot("binary32", std::nullopt,
                                             std::nullopt, std::nullopt);
       }),
       "snapshot_representation"},
      {"first_moment_negative",
       first_moment_edit([&](const CompletedResetMomentSnapshot &moment) {
         return with_bits(moment, 0xbf00'0000U);
       }),
       "admitted"},
      {"first_moment_nonfinite",
       first_moment_edit([&](const CompletedResetMomentSnapshot &moment) {
         return with_bits(moment, 0x7f80'0000U);
       }),
       "snapshot_finite_domain"},
      {"second_moment_negative",
       parameter_edit(0U,
                      [&](ParameterMembers &members) {
                        members.second =
                            with_bits(members.second, 0xbf00'0000U);
                      }),
       "snapshot_finite_domain"},
      {"product_nonfinite", product(true, 0x7fc0'0000U),
       "snapshot_finite_domain"},
      {"product_negative_zero", product(true, 0x8000'0000U),
       "snapshot_finite_domain"},
      {"product_negative", product(false, 0xbf00'0000U),
       "snapshot_finite_domain"},
      {"product_above_one", product(false, 0x3fc0'0000U),
       "snapshot_finite_domain"},
      {"product_zero", product(true, 0U), "admitted"},
      {"product_count",
       [](SnapshotParts &parts) { parts.second_products.pop_back(); },
       "snapshot_payload"},
      {"ledger_identity",
       [](SnapshotParts &parts) {
         parts.ledger_identity = std::string(64U, 'A');
       },
       "ledger_domain"},
      {"ledger_digest",
       [](SnapshotParts &parts) {
         parts.ledger_digest = std::string(64U, 'a');
       },
       "snapshot_payload"},
      {"ledger_out_of_order", ledger({entry(0U, 1U, 1U), entry(0U, 0U, 1U)}),
       "ledger_domain"},
      {"ledger_repeated", ledger({entry(0U, 0U, 1U), entry(0U, 0U, 2U)}),
       "ledger_domain"},
      {"ledger_block", ledger({entry(1U, 0U, 1U)}), "ledger_domain"},
      {"ledger_index", ledger({entry(0U, 2U, 1U)}), "ledger_domain"},
      {"ledger_generation_zero", ledger({entry(0U, 0U, 0U)}), "ledger_domain"},
      {"ledger_generation_above_maximum", ledger({entry(0U, 0U, maximum + 1U)}),
       "ledger_domain"},
      {"ledger_lawful", ledger({entry(0U, 0U, 1U), entry(0U, 1U, maximum)}),
       "admitted"},
      {"ledger_later_entry_out_of_domain",
       ledger({entry(0U, 0U, 1U), entry(0U, 1U, 0U)}), "ledger_domain"},
      {"parameter_digest",
       [](SnapshotParts &parts) {
         const auto &current = parts.parameters.front();
         parts.parameters.front() = CompletedResetParameterSnapshot(
             current.canonical_name(),
             {current.dimensions().begin(), current.dimensions().end()},
             diagnostics::CompletedResetBinary32Payload(
                 bits_of(current.parameter()), std::string(64U, 'a')),
             current.first_moment(), current.second_moment());
       },
       "snapshot_payload"},
      {"generation_other_lowercase",
       [](SnapshotParts &parts) {
         parts.fields.parameter_generation_id = std::string(64U, 'b');
       },
       "admitted"},
  }};
  // When: check_cases exercises the stated case inputs.
  check_cases(config, cases);
  // And: a configuration without an optimizer cannot authenticate one.
  const auto graph_only = kamerton::hip::engine::test_support::admit_payload(
      kamerton::hip::engine::test_support::tiny_payload(true, 1U));
  const auto snapshot = snapshot_of(parts_of(config));
  // Then: each snapshot meets its exact outcome.
  CHECK(rule_of([&] {
          detail::authenticate_snapshot(graph_only,
                                        configuration::plan_parameter_shapes(
                                            graph_only.model_configuration()),
                                        snapshot);
        }) == "diagnostics.completed_reset.input_authentication");
}

TEST_CASE(
    "Should refuse a hybrid snapshot whose eligible moment is not a complete "
    "q8 representation when given the exact before-state of a 4096-wide hybrid "
    "model, whose first q8-eligible parameter carries blockwise q8 moments") {
  // Given: the exact before-state of a 4096-wide hybrid model, whose first
  // q8-eligible parameter carries blockwise q8 moments.
  const auto config = common_support::diagnostic_configuration(
      4096U, 1U, 1U, 1U, 1U,
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
  const auto plan =
      configuration::plan_parameter_shapes(config.model_configuration());
  std::size_t eligible = static_cast<std::size_t>(plan.size());
  for (std::uint64_t index = 0U; index < plan.size(); ++index) {
    if (detail::expected_representation(
            configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
            plan.at(index)) == detail::blockwise_q8_representation) {
      eligible = static_cast<std::size_t>(index);
      break;
    }
  }
  REQUIRE(eligible < static_cast<std::size_t>(plan.size()));
  const auto q8_edit = [eligible](std::function<CompletedResetMomentSnapshot(
                                      const CompletedResetMomentSnapshot &)>
                                      edit) {
    return parameter_edit(eligible,
                          [edit = std::move(edit)](ParameterMembers &members) {
                            members.first = edit(members.first);
                          });
  };
  const std::array<SnapshotCase, 6U> cases{{
      {"exact", [](SnapshotParts &) {}, "admitted"},
      {"q8_with_binary32",
       q8_edit([](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot("blockwise_q8",
                                             support::binary32({0U}),
                                             moment.codes(), moment.scales());
       }),
       "snapshot_representation"},
      {"q8_without_codes",
       q8_edit([](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot("blockwise_q8", std::nullopt,
                                             std::nullopt, moment.scales());
       }),
       "snapshot_representation"},
      {"q8_without_scales",
       q8_edit([](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot("blockwise_q8", std::nullopt,
                                             moment.codes(), std::nullopt);
       }),
       "snapshot_representation"},
      {"q8_code_count", q8_edit([](const CompletedResetMomentSnapshot &moment) {
         return CompletedResetMomentSnapshot(
             "blockwise_q8", std::nullopt,
             support::byte_payload({std::byte{0x01}}), moment.scales());
       }),
       "snapshot_payload"},
      {"q8_scale_nonfinite",
       q8_edit([](const CompletedResetMomentSnapshot &moment) {
         auto scales = bits_of(*moment.scales());
         scales.front() = 0x7f80'0000U;
         return CompletedResetMomentSnapshot(
             "blockwise_q8", std::nullopt, moment.codes(),
             support::binary32(std::move(scales)));
       }),
       "snapshot_finite_domain"},
  }};
  // When: check_cases exercises the stated case inputs.
  // Then: each q8 moment meets its exact outcome.
  check_cases(config, cases);
}

TEST_CASE("Should mark only the selected rows and columns of a block and "
          "refuse a selection outside the parameter when given the two-neuron "
          "model's parameter plan and selections of neuron one, of neuron two "
          "(outside the up rows and down columns), and of another block") {
  // Given: the two-neuron model's parameter plan and selections of neuron
  // one, of neuron two (outside the up rows and down columns), and of
  // another block.
  const auto config = common_support::diagnostic_configuration(
      1U, 2U, 1U, 1U, 1U, configuration::OptimizerVariant::adamw32);
  const auto plan =
      configuration::plan_parameter_shapes(config.model_configuration());
  const auto slice = [](std::uint64_t block, std::uint64_t index) {
    return diagnostics::CompletedResetEventSliceSnapshot(
        block, index, 2U, 1U, std::string(64U, 'a'), std::string(64U, 'b'),
        std::string(64U, 'c'));
  };
  const auto descriptor = [&plan](configuration::GraphParameterRole role) {
    for (std::uint64_t index = 0U; index < plan.size(); ++index) {
      if (plan.at(index).graph_role() == role) {
        return plan.at(index);
      }
    }
    throw std::runtime_error("fixture parameter role is absent");
  };
  const auto up =
      descriptor(configuration::GraphParameterRole::block_up_projection_weight);
  const auto down = descriptor(
      configuration::GraphParameterRole::block_down_projection_weight);
  const auto input =
      descriptor(configuration::GraphParameterRole::input_projection_weight);
  const std::array second{slice(0U, 1U)};
  const std::array outside{slice(0U, 2U)};
  const std::array beyond{slice(0U, 3U)};
  const std::array other_block{slice(1U, 0U)};
  // When: detail::selected_elements exercises the stated case inputs.
  // Then: neuron two marks its up row and down column; selections
  // outside either are refused; other blocks and unblocked parameters are
  // untouched.
  CHECK(detail::selected_elements(up, second) ==
        std::vector<std::uint8_t>{0U, 1U});
  CHECK(detail::selected_elements(down, second) ==
        std::vector<std::uint8_t>{0U, 1U});
  CHECK(rule_of([&] {
          static_cast<void>(detail::selected_elements(up, outside));
        }) == "diagnostics.completed_reset.event_slice_inventory");
  CHECK(rule_of([&] {
          static_cast<void>(detail::selected_elements(up, beyond));
        }) == "diagnostics.completed_reset.event_slice_inventory");
  CHECK(rule_of([&] {
          static_cast<void>(detail::selected_elements(down, outside));
        }) == "diagnostics.completed_reset.event_slice_inventory");
  CHECK(detail::selected_elements(up, other_block) ==
        std::vector<std::uint8_t>{0U, 0U});
  CHECK(detail::selected_elements(input, second) ==
        std::vector<std::uint8_t>{0U});
  CHECK(rule_of([&] { static_cast<void>(detail::dimension(input, 2U)); }) ==
        "diagnostics.completed_reset.snapshot_inventory");
}

} // namespace
