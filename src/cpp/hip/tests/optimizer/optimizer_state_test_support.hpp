#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/test_expect_support.hpp"
#include "../../source/optimizer/reset/reset_internal.hpp"
#include "../engine/engine_test_support.hpp"
#include "engine/engine_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace kamerton::hip::optimizer::optimizer_state_test_support {

namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace support = kamerton::hip::engine::test_support;

// Unit-layer content identities; process-layer byte authentication is separate.
/** Preserve each test's default or model-bound carrier while mutating one byte.
 */
[[nodiscard]] inline optimizer::OptimizerStateArtifactPayloads
corrupt_state_payloads(
    const optimizer::OptimizerStateDump &dump,
    const configuration::AdmittedConfiguration *configuration = nullptr) {
  const auto &payloads = dump.payloads();
  std::vector<std::byte> descriptor(payloads.descriptor_bytes().begin(),
                                    payloads.descriptor_bytes().end());
  std::vector<std::byte> state(payloads.state_tensorpack_bytes().begin(),
                               payloads.state_tensorpack_bytes().end());
  std::vector<std::byte> ledger(
      payloads.neuron_reset_generation_ledger_bytes().begin(),
      payloads.neuron_reset_generation_ledger_bytes().end());
  state.back() ^= std::byte{1U};
  if (configuration != nullptr) {
    return optimizer::OptimizerStateArtifactPayloads(
        *configuration, std::move(descriptor), std::move(state),
        std::move(ledger));
  }
  return optimizer::OptimizerStateArtifactPayloads(
      std::move(descriptor), std::move(state), std::move(ledger));
}

inline constexpr std::string_view output_weight = "output_projection.weight";

inline constexpr std::string_view output_bias = "output_projection.bias";

inline constexpr std::array first_pattern{
    0.5F, -0.25F, 0.125F, -0.0625F, 0.75F,   -1.0F,    0.03125F, -0.015625F,
    0.0F, -0.0F,  0.3F,   -0.7F,    1.0e-4F, -1.0e-4F, 0.9F,     -0.9F};

inline constexpr std::array second_pattern{
    -0.125F, 0.75F,    -0.5F, 0.25F, -0.875F,  0.625F,  -0.03125F, 0.015625F,
    0.0625F, -0.0625F, -0.2F, 0.4F,  -2.0e-4F, 3.0e-4F, -0.6F,     0.8F};

[[nodiscard]] inline optimizer::OptimizerStepContentIdentities
step_content(bool freeze = false) {
  return {.input_sha256 = std::string(64U, 'a'),
          .target_sha256 = std::string(64U, 'b'),
          .freeze_selection_sha256 =
              freeze ? std::optional(std::string(64U, 'c')) : std::nullopt};
}

[[nodiscard]] inline std::string word_digest(std::span<const float> values) {
  std::vector<std::byte> bytes;
  for (const float value : values) {
    const auto word = std::bit_cast<std::uint32_t>(value);
    for (std::uint32_t shift = 0U; shift < 32U; shift += 8U) {
      bytes.push_back(static_cast<std::byte>((word >> shift) & 0xffU));
    }
  }
  return kamerton::cryptography::sha256_hex(bytes);
}

[[nodiscard]] inline const optimizer::OptimizerParameterState &
parameter_state(const optimizer::OptimizerState &state, std::string_view name) {
  const auto found =
      std::ranges::find_if(state.parameter_states(), [name](const auto &entry) {
        return entry.canonical_name() == name;
      });
  support::expect(found != state.parameter_states().end(),
                  "missing expected parameter state");
  return *found;
}

[[nodiscard]] inline std::string
fp32_optimizer_payload(bool include_output_bias, std::uint64_t output_width,
                       std::optional<configuration::OptimizerVariant> variant) {
  std::string payload =
      support::tiny_payload(include_output_bias, output_width);
  support::replace_once(payload, "\"accumulation_dtype\":\"fp64\"",
                        "\"accumulation_dtype\":\"fp32\"");
  support::replace_once(payload, "\"compute_dtype\":\"bf16\"",
                        "\"compute_dtype\":\"fp32\"");
  support::replace_once(payload, "\"storage_dtype\":\"bf16\"",
                        "\"storage_dtype\":\"fp32\"");
  if (variant.has_value()) {
    std::string optimizer(support::current_optimizer_payload);
    if (*variant ==
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit) {
      support::replace_once(optimizer, "\"adamw32\"",
                            "\"hybrid_blockwise_adamw8bit\"");
    }
    support::replace_once(payload, "\"optimizer_configuration\":null",
                          "\"optimizer_configuration\":" + optimizer);
  }
  return payload;
}

/** Canonical optimizer KAT configuration (fp32 compute, ordinary values). */
[[nodiscard]] inline configuration::AdmittedConfiguration canonical_fixture(
    bool partial,
    configuration::OptimizerVariant variant =
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit) {
  std::string payload =
      fp32_optimizer_payload(true, partial ? 241U : 1U, variant);
  if (partial) {
    support::replace_once(payload, "\"input_width\":1", "\"input_width\":241");
    support::replace_once(payload, "\"model_width\":1", "\"model_width\":17");
    support::replace_once(payload, "\"intermediate_width\":1",
                          "\"intermediate_width\":241");
  }
  return support::admit_payload(payload);
}

/** Canonical KAT parameters: zero except a unit output weight (and bias). */
[[nodiscard]] inline engine::ParameterRegistry
canonical_parameters(const engine::ParameterRegistry &source,
                     bool biased_scalar = false) {
  std::vector<std::vector<float>> values;
  for (const auto &entry : source.entries()) {
    const bool unit = entry.canonical_name() == output_weight ||
                      (biased_scalar && entry.canonical_name() == output_bias);
    values.emplace_back(entry.tensor().values().size(), unit ? 1.0F : 0.0F);
  }
  return optimizer::detail::build_parameter_registry(source, std::move(values));
}

template <typename FillValues>
[[nodiscard]] inline engine::GradientRegistry
build_gradients(const engine::ParameterRegistry &parameters,
                FillValues &&fill_values) {
  std::vector<engine::GradientRegistryEntry> entries;
  entries.reserve(parameters.entries().size());
  for (std::size_t entry_index = 0U; entry_index < parameters.entries().size();
       ++entry_index) {
    const auto &parameter = parameters.entries()[entry_index];
    std::vector<float> values(parameter.tensor().values().size(), 0.0F);
    fill_values(entry_index, parameter, values);
    entries.push_back(engine::detail::GradientRegistryBuilder::entry(
        parameter.canonical_name(),
        dtypes::OwnedTensor<float>(std::move(values), parameter.shape())));
  }
  return engine::detail::GradientRegistryBuilder::build(parameters,
                                                        std::move(entries));
}

/** Canonical KAT gradients on the output head only. */
[[nodiscard]] inline engine::GradientRegistry
canonical_gradients(const engine::ParameterRegistry &source, float tail,
                    std::span<const float> pattern, float bias = 0.0F) {
  return build_gradients(
      source, [&](std::size_t, const auto &entry, std::vector<float> &values) {
        if (entry.canonical_name() == output_weight) {
          for (std::size_t index = 0U; index < values.size(); ++index) {
            values[index] = pattern[index % pattern.size()];
          }
          values.back() = tail;
        } else if (entry.canonical_name() == output_bias) {
          std::ranges::fill(values, bias);
        }
      });
}

/** Deterministic nonzero finite gradients bound to one parameter generation. */
[[nodiscard]] inline engine::GradientRegistry
deterministic_gradients(const engine::ParameterRegistry &parameters,
                        std::size_t phase = 0U) {
  return build_gradients(parameters, [&](std::size_t entry_index, const auto &,
                                         std::vector<float> &values) {
    for (std::size_t index = 0U; index < values.size(); ++index) {
      const float candidate =
          first_pattern[(index + entry_index + phase) % first_pattern.size()];
      values[index] = candidate == 0.0F ? 0.125F : candidate;
    }
  });
}

[[nodiscard]] inline engine::GradientRegistry
gradients_for(const engine::InitializedEngine &initialized) {
  return deterministic_gradients(initialized.parameter_registry());
}

[[nodiscard]] inline configuration::AdmittedConfiguration
training_configuration(configuration::OptimizerVariant variant =
                           configuration::OptimizerVariant::adamw32,
                       bool wide = false) {
  std::string payload = fp32_optimizer_payload(true, 1U, variant);
  if (wide) {
    support::replace_once(payload, "\"input_width\":1", "\"input_width\":64");
    support::replace_once(payload, "\"model_width\":1", "\"model_width\":64");
  }
  return support::admit_payload(payload);
}

[[nodiscard]] inline engine::GradientRegistry
wide_gradients_for(const engine::InitializedEngine &initialized) {
  return deterministic_gradients(initialized.parameter_registry(), 1U);
}

template <typename Operation>
void require_optimizer_error(Operation &&operation,
                             optimizer::OptimizerErrorCode code) {
  ::kamerton::test::expect_error_code<optimizer::OptimizerError>(
      std::forward<Operation>(operation), code,
      "optimizer refusal code changed", "optimizer operation did not refuse");
}

[[nodiscard]] inline std::span<const float>
fp32_moment(const optimizer::OptimizerMomentStorage &storage) {
  return std::get<dtypes::OwnedTensor<float>>(storage).values();
}

[[nodiscard]] inline std::string repeated_byte_hex(char low_nibble) {
  std::string result;
  result.reserve(64U);
  for (std::size_t index = 0U; index < 32U; ++index) {
    result.push_back('0');
    result.push_back(low_nibble);
  }
  return result;
}

using ::kamerton::test::binary32_payload;

[[nodiscard]] inline optimizer::OptimizerResetTensorMaterial
reset_tensor(std::string name, float value,
             optimizer::OptimizerResetTensorAxis axis,
             std::uint64_t fixed_index) {
  std::vector<std::byte> payload = binary32_payload(value);
  std::string identity = kamerton::cryptography::sha256_hex(payload);
  return {
      .parameter_name = std::move(name),
      .axis = axis,
      .fixed_index = fixed_index,
      .extent = 1U,
      .payload = std::move(payload),
      .payload_sha256 = std::move(identity),
  };
}

class ExactResetMaterialProvider final
    : public optimizer::OptimizerResetMaterialProvider {
public:
  explicit ExactResetMaterialProvider(bool corrupt_provider = false,
                                      bool mutate_request = false)
      : corrupt_provider_(corrupt_provider), mutate_request_(mutate_request) {}

  [[nodiscard]] optimizer::OptimizerResetMaterialResult materialize(
      const optimizer::OptimizerResetMaterialRequest &request) const override {
    ++call_count_;
    auto echo = request;
    if (mutate_request_) {
      echo.configuration_sha256 = std::string(64U, '3');
    }
    std::vector<optimizer::OptimizerResetSliceMaterial> slices;
    for (const optimizer::OptimizerResetSelection &selection :
         request.selections) {
      support::expect(selection.coordinate.block_number == 0U,
                      "tiny reset provider received another block");
      const std::string prefix = "blocks.00000000.";
      slices.push_back({
          .selection = selection,
          .up_projection_row =
              reset_tensor(prefix + "up_projection.weight", 2.0F,
                           optimizer::OptimizerResetTensorAxis::row,
                           selection.coordinate.intermediate_index),
          .gate_projection_row =
              reset_tensor(prefix + "gate_projection.weight", 3.0F,
                           optimizer::OptimizerResetTensorAxis::row,
                           selection.coordinate.intermediate_index),
          .down_projection_column =
              reset_tensor(prefix + "down_projection.weight", 4.0F,
                           optimizer::OptimizerResetTensorAxis::column,
                           selection.coordinate.intermediate_index),
      });
    }
    return {
        .request = std::move(echo),
        .provider_identity =
            corrupt_provider_
                ? "kamerton:reset-material-provider:wrong"
                : std::string(optimizer::reset_material_provider_identity),
        .seed_identity = request.parameter_seed_identity,
        .route_identity = std::string(optimizer::reset_material_route_identity),
        .initialization_lineage_identity_sha256 =
            request.initialization_lineage_identity_sha256,
        .slices = std::move(slices),
    };
  }

  [[nodiscard]] std::size_t call_count() const noexcept { return call_count_; }

private:
  bool corrupt_provider_;
  bool mutate_request_;
  mutable std::size_t call_count_ = 0U;
};

[[nodiscard]] inline configuration::AuthenticatedInitializationRecord
initialization_record(
    const configuration::AdmittedConfiguration &config,
    const configuration::AuthenticatedInitializationInput &input,
    const engine::InitializedEngine &initialized) {
  const auto parameters = engine::dump_state(initialized);
  const auto state =
      optimizer::create_state(config, initialized.parameter_registry());
  const auto state_bytes = optimizer::dump_state_tensorpack(
      config, initialized.parameter_registry(), state);
  return configuration::make_initialization_record(
      config.model_configuration(), input,
      configuration::InitializationTensorReference(
          configuration::InitializationTensorRole::parameters,
          "initial.parameters", parameters.artifact().byte_count(),
          parameters.artifact().sha256()),
      initialized.parameter_generation_identity().value(),
      configuration::InitializationTensorReference(
          configuration::InitializationTensorRole::optimizer_state,
          "initial.optimizer", state_bytes.size(),
          kamerton::cryptography::sha256_hex(state_bytes)));
}

[[nodiscard]] inline optimizer::OptimizerResetRequest reset_request(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::OptimizerStateDump &dump,
    const configuration::AuthenticatedInitializationRecord &initialization,
    std::vector<optimizer::OptimizerResetCoordinate> coordinates) {
  const auto ledger = dump.payloads().neuron_reset_generation_ledger_bytes();
  const std::string ledger_sha256 = kamerton::cryptography::sha256_hex(ledger);
  return optimizer::OptimizerResetRequest(
      std::move(coordinates),
      std::vector<std::byte>(ledger.begin(), ledger.end()),
      optimizer::OptimizerResetAuthorityValues(
          std::string(optimizer::reset_configuration_identity),
          configuration.configuration_sha256(),
          parameters.generation_identity().value(),
          initialization.parameter_seed_identity(), ledger_sha256,
          initialization.sha256(), std::string(64U, '1'), std::nullopt,
          ::kamerton::configuration::optimizer_reset_prng_semantics_id()));
}

struct FreshOptimizerContext final {
  configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine initialized;
  configuration::AuthenticatedInitializationRecord lineage;
  optimizer::OptimizerStateAndLedger current;
};

[[nodiscard]] inline FreshOptimizerContext
make_fresh_optimizer_context(std::uint64_t seed) {
  const auto initialization = support::initialization(seed);
  auto config = training_configuration();
  auto engine_owner = engine::initialize(config, initialization);
  auto lineage = initialization_record(config, initialization, engine_owner);
  optimizer::OptimizerStateAndLedger current(
      optimizer::create_state(config, engine_owner.parameter_registry()),
      optimizer::NeuronResetGenerationLedger::root(lineage.sha256()));
  return FreshOptimizerContext{.configuration = std::move(config),
                               .initialized = std::move(engine_owner),
                               .lineage = std::move(lineage),
                               .current = std::move(current)};
}

inline void expect_preserved_fingerprint_fresh_generation(
    const engine::ParameterRegistry &previous,
    const engine::ParameterRegistry &next, std::string_view fingerprint_message,
    std::string_view generation_message) {
  support::expect(next.fingerprint_sha256() == previous.fingerprint_sha256(),
                  fingerprint_message);
  support::expect(next.generation_identity() != previous.generation_identity(),
                  generation_message);
}

struct FrozenParameterBitSummary final {
  std::size_t frozen_elements = 0U;
  std::size_t active_changed = 0U;
};

/** Verifies every element belonging to a frozen cohort preserved its exact
 * binary32 bits across one optimizer step and counts active bit changes. */
[[nodiscard]] inline FrozenParameterBitSummary
verify_frozen_parameter_bits(const configuration::ModelConfiguration &model,
                             const engine::ParameterRegistry &before,
                             const engine::ParameterRegistry &after,
                             const std::set<std::uint64_t> &frozen_set,
                             std::string_view message) {
  FrozenParameterBitSummary summary;
  for (std::size_t p = 0U; p < before.entries().size(); ++p) {
    const auto &before_entry = before.entries()[p];
    const auto &after_entry = after.entries()[p];
    const auto before_vals = before_entry.tensor().values();
    const auto after_vals = after_entry.tensor().values();
    for (std::size_t idx = 0U; idx < before_vals.size(); ++idx) {
      const auto cohort = optimizer::detail::cohort_ordinal(
          model, before_entry.descriptor(), idx);
      if (frozen_set.contains(cohort)) {
        ++summary.frozen_elements;
        support::expect(std::bit_cast<std::uint32_t>(after_vals[idx]) ==
                            std::bit_cast<std::uint32_t>(before_vals[idx]),
                        message);
      } else if (std::bit_cast<std::uint32_t>(after_vals[idx]) !=
                 std::bit_cast<std::uint32_t>(before_vals[idx])) {
        ++summary.active_changed;
      }
    }
  }
  return summary;
}

/** Synthesize a valid update_count==1 host candidate for host-only reset,
 * publication, and ownership transfer tests without invoking host AdamW math.
 */
[[nodiscard]] inline optimizer::OptimizerStepCandidate make_aged_host_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const optimizer::OptimizerStepContentIdentities &content,
    const engine::ParameterRegistry &source_parameters,
    const optimizer::OptimizerState &fresh_state, float parameter_delta = 0.0F,
    bool nonzero_fp32_moments = true) {
  std::vector<std::vector<float>> values;
  values.reserve(source_parameters.entries().size());
  for (const auto &entry : source_parameters.entries()) {
    std::vector<float> updated(entry.tensor().values().begin(),
                               entry.tensor().values().end());
    if (parameter_delta != 0.0F && !updated.empty()) {
      updated.front() += parameter_delta;
    }
    values.push_back(std::move(updated));
  }
  auto next_parameters = optimizer::detail::build_parameter_registry(
      source_parameters, std::move(values));
  const auto next_generation = optimizer::detail::derive_update_generation(
      configuration, content, source_parameters, fresh_state,
      optimizer::OptimizerFreezeSelection({}));
  const auto fingerprint = next_parameters.fingerprint_sha256();
  next_parameters = engine::detail::ParameterRegistryBuilder::adopt_generation(
      std::move(next_parameters), next_generation, fingerprint);
  std::vector<optimizer::OptimizerParameterState> moments;
  moments.reserve(fresh_state.parameter_states().size());
  for (std::size_t index = 0U; index < fresh_state.parameter_states().size();
       ++index) {
    const auto &previous = fresh_state.parameter_states()[index];
    if (nonzero_fp32_moments &&
        std::holds_alternative<dtypes::OwnedTensor<float>>(
            previous.first_moment())) {
      const auto &entry = next_parameters.entries()[index];
      const auto count = entry.tensor().values().size();
      moments.push_back(optimizer::detail::OptimizerStateAccess::parameter(
          entry.canonical_name(),
          dtypes::OwnedTensor<float>(std::vector<float>(count, 0.25F),
                                     entry.shape()),
          dtypes::OwnedTensor<float>(std::vector<float>(count, 0.5F),
                                     entry.shape())));
    } else {
      moments.push_back(previous);
    }
  }
  const auto cohorts = fresh_state.cohort_ages().first_beta_product().size();
  auto ages = optimizer::detail::OptimizerStateAccess::ages(
      std::vector<float>(cohorts, 0.9F), std::vector<float>(cohorts, 0.999F),
      1U);
  auto next_state = optimizer::detail::OptimizerStateAccess::bound_state(
      configuration, next_parameters, fresh_state.optimizer_variant(),
      std::move(moments), std::move(ages));
  return optimizer::detail::OptimizerStateAccess::step(
      std::move(next_parameters), std::move(next_state));
}

} // namespace kamerton::hip::optimizer::optimizer_state_test_support
