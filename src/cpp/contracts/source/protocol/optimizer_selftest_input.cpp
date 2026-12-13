#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"

#include <array>
#include <utility>

#include "selftest_input_internal.hpp"

namespace kamerton::contracts::protocol {
namespace {
namespace wire = detail;
using selftest_input_internal::authenticated_json;
using selftest_input_internal::invalid;
using selftest_input_internal::role;
using selftest_input_internal::source;
using selftest_input_internal::text;
constexpr std::string_view tensor = "kamerton:tensorpack:1.0";
constexpr std::string_view media = "application/vnd.kamerton.tensorpack.v1";

OptimizerApplyInputs apply_inputs(const wire::JsonValue::Array &artifacts,
                                  std::size_t index) {
  const auto prefix = "apply0" + std::to_string(index) + "_";
  constexpr std::string_view state = "kamerton:optimizer_state:1.0";
  return {
      .parameters =
          source(artifacts, prefix + "starting_parameters", tensor, media),
      .descriptor = source(artifacts, prefix + "starting_optimizer_state",
                           state, "application/json"),
      .state_tensorpack =
          source(artifacts, prefix + "starting_optimizer_state_tensorpack",
                 tensor, media),
      .ledger = source(artifacts, prefix + "starting_neuron_reset_ledger",
                       state, "application/json"),
      .freeze_selection =
          source(artifacts, prefix + "freeze_selection",
                 engine_protocol_contract_id, "application/json"),
  };
}
} // namespace

OptimizerSelftestTemplate
decode_optimizer_selftest_template(std::span<const std::byte> bytes,
                                   const ArtifactReference &selected) {
  auto [numeric_mode, selected_manifests] =
      selftest_input_internal::decode_selftest_template_manifests<2U>(
          bytes, selected, "optimizer_apply_kat");
  if (selected_manifests[0U] == selected_manifests[1U]) {
    invalid();
  }
  return {
      .numeric_mode = std::move(numeric_mode),
      .case_manifests = std::move(selected_manifests),
  };
}

OptimizerSelftestSources
decode_optimizer_selftest_sources(std::span<const std::byte> bytes,
                                  const OptimizerSelftestTemplate &selected,
                                  std::size_t variant_index) {
  if (variant_index >= selected.case_manifests.size()) {
    invalid();
  }
  const auto document =
      authenticated_json(bytes, selected.case_manifests[variant_index]);
  const auto &object = wire::require_object(document, role);
  selftest_input_internal::require_case_manifest_fields(object);
  constexpr std::array cases{
      std::string_view{"adamw32_four_apply_v1"},
      std::string_view{"hybrid_q8_four_apply_v1"},
  };
  constexpr std::array variants{
      std::string_view{"adamw32_mse_biasless"},
      std::string_view{"hybrid_cross_entropy_output_bias"},
  };
  if (text(object, "case_id") != cases[variant_index] ||
      text(object, "variant_id") != variants[variant_index] ||
      text(object, "numeric_mode") != selected.numeric_mode) {
    invalid();
  }
  const auto &artifacts = selftest_input_internal::unique_artifacts(object);
  std::vector<OptimizerApplyInputs> applies;
  for (std::size_t index = 1U; index <= 4U; ++index) {
    applies.push_back(apply_inputs(artifacts, index));
  }
  return {
      .optimizer_variant =
          variant_index == 0U ? "adamw32" : "hybrid_blockwise_adamw8bit",
      .configuration = source(artifacts, "configuration",
                              "kamerton:configuration:1.0", "application/json"),
      .input = source(artifacts, "logical_input", tensor, media),
      .target = source(artifacts, "logical_target", tensor, media),
      .applies = std::move(applies),
  };
}
} // namespace kamerton::contracts::protocol
