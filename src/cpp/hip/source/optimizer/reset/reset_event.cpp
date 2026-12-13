#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "reset_internal.hpp"
#include "reset_representation.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "../persistence/persistence_internal.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] bool valid_parameter_seed(std::string_view value) noexcept {
  if (value.size() != 18U || !value.starts_with("0x")) {
    return false;
  }
  return std::ranges::all_of(value.substr(2U), [](char character) {
    return (character >= '0' && character <= '9') ||
           (character >= 'a' && character <= 'f');
  });
}

void validate_authorities(const ResetEventAuthorities &authorities) {
  const std::string_view required[]{
      authorities.action_identity_sha256,
      authorities.initialization_event_identity_sha256,
      authorities.pre_parameter_generation.value(),
      authorities.post_parameter_generation.value(),
      authorities.pre_generation_ledger_sha256,
      authorities.post_generation_ledger_sha256,
  };
  for (const std::string_view identity : required) {
    if (!lowercase_sha256(identity)) {
      throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                           "reset event authority is invalid");
    }
  }
  if ((authorities.policy_identity_sha256.has_value() &&
       !lowercase_sha256(*authorities.policy_identity_sha256)) ||
      !valid_parameter_seed(authorities.parameter_seed)) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         "reset event optional authority is invalid");
  }
}

[[nodiscard]] std::vector<std::byte> bytes_from_ascii(std::string_view text) {
  const auto bytes = std::as_bytes(std::span(text.data(), text.size()));
  return {bytes.begin(), bytes.end()};
}

std::vector<std::byte> encode_event(const OptimizerResetEvent &event,
                                    bool include_post_generation) {
  return ::kamerton::optimizer::representation::encode_event(
      event_representation(event), include_post_generation);
}

[[nodiscard]] engine::ParameterGenerationIdentity
event_generation(const OptimizerResetEvent &event) {
  const auto projection = encode_event(event, false);
  auto preimage = bytes_from_ascii("kamerton:cpp_hip:reset-generation:1\n");
  preimage.insert(preimage.end(), projection.begin(), projection.end());
  return engine::ParameterGenerationIdentity(wire::sha256_hex(preimage));
}

} // namespace

std::vector<std::byte> encode_reset_event(const OptimizerResetEvent &event) {
  return encode_event(event, true);
}

BuiltResetEvent
build_reset_event(ResetEventAuthorities authorities,
                  std::span<const AuthenticatedResetSlice> slices,
                  std::span<const std::string> up_projection_names,
                  std::span<const std::string> gate_projection_names,
                  std::span<const std::string> down_projection_names) {
  validate_authorities(authorities);
  if (slices.empty() || up_projection_names.size() != slices.size() ||
      gate_projection_names.size() != slices.size() ||
      down_projection_names.size() != slices.size()) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         "reset event slice inventory changed");
  }
  std::vector<OptimizerResetEventSlice> event_slices;
  event_slices.reserve(slices.size());
  for (std::size_t index = 0U; index < slices.size(); ++index) {
    const auto &slice = slices[index];
    event_slices.push_back(OptimizerResetAccess::event_slice(
        slice.selection,
        slice_sha256(up_projection_names[index], slice.up_projection_row),
        slice_sha256(gate_projection_names[index], slice.gate_projection_row),
        slice_sha256(down_projection_names[index],
                     slice.down_projection_column)));
  }
  const OptimizerResetEvent projection_source =
      OptimizerResetAccess::event(authorities, event_slices);
  // The post-generation member is absent, not null or a placeholder, in
  // this complete canonical event projection. The domain is cpp_hip-private.
  authorities.post_parameter_generation = event_generation(projection_source);
  OptimizerResetEvent event = OptimizerResetAccess::event(
      std::move(authorities), std::move(event_slices));
  std::vector<std::byte> payload = encode_reset_event(event);
  std::string identity = wire::sha256_hex(payload);
  return BuiltResetEvent{
      .event = std::move(event),
      .payload = std::move(payload),
      .sha256 = std::move(identity),
  };
}

namespace {

OptimizerResetEvent decode_reset_event(std::span<const std::byte> bytes,
                                       const PayloadIdentity &identity) {
  namespace artifact = ::kamerton::optimizer::representation;
  const auto represented = [&] {
    try {
      return artifact::decode_event(bytes, identity.byte_count(),
                                    identity.sha256());
    } catch (const artifact::ArtifactError &error) {
      throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
    }
  }();
  if (represented.optimizer_variant != "adamw32" &&
      represented.optimizer_variant != "hybrid_blockwise_adamw8bit") {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "reset event optimizer binding is unsupported");
  }
  ResetEventAuthorities authorities{
      .action_identity_sha256 = represented.action_identity_sha256,
      .initialization_event_identity_sha256 =
          represented.initialization_event_identity_sha256,
      .policy_identity_sha256 = represented.policy_identity_sha256,
      .parameter_seed = represented.parameter_seed,
      .optimizer_variant =
          represented.optimizer_variant == "adamw32"
              ? configuration::OptimizerVariant::adamw32
              : configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
      .pre_parameter_generation = engine::ParameterGenerationIdentity(
          represented.pre_parameter_generation_id),
      .post_parameter_generation = engine::ParameterGenerationIdentity(
          represented.post_parameter_generation_id),
      .pre_generation_ledger_sha256 = represented.pre_generation_ledger_sha256,
      .post_generation_ledger_sha256 =
          represented.post_generation_ledger_sha256,
  };
  validate_authorities(authorities);
  std::vector<OptimizerResetEventSlice> slices;
  slices.reserve(represented.selected_slices.size());
  for (const auto &slice : represented.selected_slices) {
    slices.push_back(OptimizerResetAccess::event_slice(
        slice.selection, slice.up_projection_row_sha256,
        slice.gate_projection_row_sha256, slice.down_projection_column_sha256));
  }
  return OptimizerResetAccess::event(std::move(authorities), std::move(slices));
}

} // namespace

} // namespace kamerton::hip::optimizer::detail

namespace kamerton::hip::optimizer {
namespace {

void validate_reset_selections(const configuration::ModelConfiguration &model,
                               const engine::ParameterRegistry &parameters,
                               const NeuronResetGenerationLedger &ledger,
                               const OptimizerResetEvent &event) {
  for (const auto &slice : event.selected_slices()) {
    const auto &selection = slice.selection();
    const auto &coordinate = selection.coordinate;
    const auto found =
        std::ranges::find_if(ledger.entries(), [&](const auto &row) {
          return row.block_number() == coordinate.block_number &&
                 row.intermediate_index() == coordinate.intermediate_index;
        });
    if (found == ledger.entries().end() ||
        found->neuron_reset_generation() != selection.neuron_reset_generation) {
      throw OptimizerError(
          OptimizerErrorCode::invalid_reset_request,
          "last reset selections do not join the current ledger");
    }
    const auto parameter =
        std::ranges::find_if(parameters.entries(), [&](const auto &entry) {
          const auto &descriptor = entry.descriptor();
          const auto block = descriptor.block_ordinal();
          return descriptor.graph_role() == configuration::GraphParameterRole::
                                                block_up_projection_weight &&
                 block.has_value() && *block == coordinate.block_number;
        });
    if (parameter == parameters.entries().end() ||
        coordinate.intermediate_index >= parameter->shape().dimension(0U)) {
      throw OptimizerError(
          OptimizerErrorCode::invalid_reset_request,
          "last reset selection is outside the admitted parameter plan");
    }
    const auto flat_index =
        coordinate.intermediate_index * parameter->shape().dimension(1U);
    if (selection.update_cohort_ordinal !=
        detail::cohort_ordinal(model, parameter->descriptor(), flat_index)) {
      throw OptimizerError(
          OptimizerErrorCode::invalid_reset_request,
          "last reset cohort differs from the admitted optimizer plan");
    }
  }
}

} // namespace

OptimizerResetEvent load_reset_event(std::span<const std::byte> bytes,
                                     const PayloadIdentity &identity) {
  try {
    return detail::decode_reset_event(bytes, identity);
  } catch (const OptimizerError &error) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
  }
}

OptimizerResetEvent
load_reset_event(std::span<const std::byte> bytes,
                 const PayloadIdentity &identity,
                 const configuration::ModelConfiguration &model,
                 const engine::ParameterRegistry &parameters,
                 const NeuronResetGenerationLedger &ledger) {
  auto event = load_reset_event(bytes, identity);
  validate_reset_selections(model, parameters, ledger, event);
  return event;
}

} // namespace kamerton::hip::optimizer
