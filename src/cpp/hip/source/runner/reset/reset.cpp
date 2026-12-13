#include "../capability/capability_route.hpp"
#include "../runner_internal.hpp"
#include "../training/training_internal.hpp"
#include "reset_internal.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/initialization.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/neuron_reset.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/reset.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/hip/runner/publication.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include <algorithm>

#include "../../backend/hip_device/hip_device_executor.hpp"
#include "../../backend/optimizer_device/optimizer_device_port.hpp"
#include "../../optimizer/device/device_reset.hpp"
#endif

/** PROTOCOL-001 ordinary reset-neurons (explicit neuron reset) on the host
 * route: the six state/lineage/selection inputs, one reset action over the
 * authenticated initial or producer-bound state, and four next-state artifacts
 * plus the produced neuron reset event in one report-last transaction. The
 * runner composes the engine-owned PRNG-001 reset material with the
 * optimizer-owned OPT-AGE-001 transaction through the optimizer's material
 * port. */
namespace kamerton::hip::runner::detail {
namespace {
constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
constexpr std::string_view role_error =
    "reset-neurons artifact type differs from its configured role";

/** The contract of one reset-neurons output role, or nothing. */
[[nodiscard]] std::optional<std::string_view>
output_contract(std::string_view role) noexcept {
  if (role == "neuron_reset_event") {
    return ::kamerton::contracts::protocol::engine_protocol_contract_id;
  }
  return next_state_output_contract(role);
}

/** One canonical unsigned-decimal ASCII string: no sign, no leading zero. */
[[nodiscard]] std::uint64_t canonical_decimal(const JsonValue &value) {
  try {
    return ::kamerton::runner::canonical_report_count(
        value, {
                   .role = "reset coordinate",
               });
  } catch (const RunnerError &) {
    usage("reset coordinates must be canonical unsigned-decimal strings");
  }
}

/** PROTOCOL-001 reset_selection_leaf: exact canonical JSON with the closed
 * selected_coordinates member, a nonempty array of closed coordinate objects,
 * numerically ascending by block then intermediate, unique, and inside the
 * configured block_count and intermediate_width. */
[[nodiscard]] std::vector<optimizer::OptimizerResetCoordinate>
admit_reset_selection(const ::kamerton::artifacts::ArtifactPayload &payload,
                      const configuration::ModelConfiguration &model) {
  const auto document = canonical_training_record(payload);
  const auto &object = require_object(document, "reset_selection");
  constexpr std::array<std::string_view, 1U> fields{"selected_coordinates"};
  require_exact_fields(object, fields, "reset_selection");
  const auto &values = require_array(
      required(object, fields.front(), "reset_selection"), "coordinates");
  if (values.empty()) {
    usage("reset selection must name at least one coordinate");
  }
  constexpr std::array<std::string_view, 2U> coordinate_fields{
      "block_number",
      "intermediate_index",
  };
  std::vector<optimizer::OptimizerResetCoordinate> coordinates;
  for (const auto &value : values) {
    const auto &entry = require_object(value, "reset coordinate");
    require_exact_fields(entry, coordinate_fields, "reset coordinate");
    const optimizer::OptimizerResetCoordinate coordinate{
        .block_number =
            canonical_decimal(required(entry, "block_number", "coordinate")),
        .intermediate_index = canonical_decimal(
            required(entry, "intermediate_index", "coordinate")),
    };
    if (std::cmp_greater_equal(coordinate.block_number, model.block_count()) ||
        std::cmp_greater_equal(coordinate.intermediate_index,
                               model.intermediate_width()) ||
        (!coordinates.empty() && !(coordinates.back() < coordinate))) {
      usage("reset coordinates must be ascending, unique and inside the "
            "configured model");
    }
    coordinates.push_back(coordinate);
  }
  return coordinates;
}

/** GRAPH-001 name of one block matrix. */
[[nodiscard]] std::string block_parameter(std::uint64_t block_number,
                                          std::string_view matrix) {
  const std::string digits = std::to_string(block_number);
  if (digits.size() > 8U) {
    throw std::logic_error("block ordinal exceeds the GRAPH-001 name grammar");
  }
  return "blocks." + std::string(8U - digits.size(), '0') + digits + "." +
         std::string(matrix) + ".weight";
}

/** One slice as provider-owned little-endian binary32 material. */
[[nodiscard]] optimizer::OptimizerResetTensorMaterial
tensor_material(std::string parameter_name,
                optimizer::OptimizerResetTensorAxis axis,
                std::uint64_t fixed_index, std::span<const float> values) {
  std::vector<std::byte> payload;
  payload.reserve(values.size() * sizeof(float));
  for (const float value : values) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (std::size_t byte = 0U; byte < sizeof(float); ++byte) {
      payload.push_back(static_cast<std::byte>((bits >> (8U * byte)) & 0xffU));
    }
  }
  std::string digest = cryptography::sha256_hex(payload);
  return {
      .parameter_name = std::move(parameter_name),
      .axis = axis,
      .fixed_index = fixed_index,
      .extent = static_cast<std::uint64_t>(values.size()),
      .payload = std::move(payload),
      .payload_sha256 = std::move(digest),
  };
}

using ::kamerton::runner::copy_bytes;

} // namespace

EngineResetMaterial::EngineResetMaterial(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    std::string current_generation)
    : configuration_(&configuration), initialization_(&initialization),
      current_generation_(std::move(current_generation)) {}

void EngineResetMaterial::authenticate(
    const optimizer::OptimizerResetMaterialRequest &request) const {
  if (request.configuration_identity !=
          optimizer::reset_configuration_identity ||
      request.configuration_sha256 != configuration_->configuration_sha256() ||
      request.current_parameter_generation_id != current_generation_ ||
      request.parameter_seed_identity !=
          initialization_->parameter_seed_identity() ||
      request.initialization_lineage_identity_sha256 !=
          initialization_->sha256() ||
      request.prng_semantics_id !=
          ::kamerton::configuration::optimizer_reset_prng_semantics_id()) {
    throw optimizer::OptimizerError(
        optimizer::OptimizerErrorCode::invalid_reset_request,
        "reset material request differs from the admitted request");
  }
}

optimizer::OptimizerResetMaterialResult EngineResetMaterial::materialize(
    const optimizer::OptimizerResetMaterialRequest &request) const {
  authenticate(request);
  const auto &model = configuration_->model_configuration();
  std::vector<optimizer::OptimizerResetSliceMaterial> slices;
  slices.reserve(request.selections.size());
  for (const auto &selection : request.selections) {
    const auto &coordinate = selection.coordinate;
    const auto weights = engine::materialize_neuron_reset_weights(
        model, initialization_->parameter_seed(), coordinate.block_number,
        coordinate.intermediate_index, selection.neuron_reset_generation);
    slices.push_back({
        .selection = selection,
        .up_projection_row = tensor_material(
            block_parameter(coordinate.block_number, "up_projection"),
            optimizer::OptimizerResetTensorAxis::row,
            coordinate.intermediate_index, weights.up_projection_row),
        .gate_projection_row = tensor_material(
            block_parameter(coordinate.block_number, "gate_projection"),
            optimizer::OptimizerResetTensorAxis::row,
            coordinate.intermediate_index, weights.gate_projection_row),
        .down_projection_column = tensor_material(
            block_parameter(coordinate.block_number, "down_projection"),
            optimizer::OptimizerResetTensorAxis::column,
            coordinate.intermediate_index, weights.down_projection_column),
    });
  }
  return {
      .request = request,
      .provider_identity =
          std::string(optimizer::reset_material_provider_identity),
      .seed_identity = request.parameter_seed_identity,
      .route_identity = std::string(optimizer::reset_material_route_identity),
      .initialization_lineage_identity_sha256 =
          request.initialization_lineage_identity_sha256,
      .slices = std::move(slices),
  };
}

void validate_reset_neurons_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  // NAMESPACE-001 null_rule: a reset has no batch, so its workload is null.
  const auto optional = optional_authority_input_count(request);
  const bool has_producer = has_parameter_producer_input(request);
  if (configuration.workload_configuration().has_value() ||
      !configuration.optimizer_configuration().has_value() ||
      request.inputs().size() != 6U + optional ||
      request.expected_outputs().size() != 5U) {
    usage("reset-neurons requires an optimizer, a null workload, six inputs "
          "and five outputs");
  }
  validate_request_role_inventories(
      request,
      [](std::string_view name) {
        return shared_training_input_contract(name, "reset_selection");
      },
      {
          .unexpected_role =
              "reset-neurons input inventory contains an unexpected role",
          .role_error = role_error,
          .has_producer = has_producer,
          .reset_history_error =
              "reset history requires its parameter producer report",
      },
      output_contract,
      "reset-neurons output inventory contains an unexpected role");
}

std::uint64_t reset_neurons_input_limit(
    const configuration::AdmittedConfiguration &configuration,
    const ::kamerton::contracts::protocol::ArtifactReference &reference) {
  // Both TensorPacks have model-derived bounds; descriptor, ledger, record and
  // selection keep their independent existing JSON control bounds.
  if (reference.name() == "optimizer_state_tensorpack") {
    return optimizer::maximum_state_tensorpack_bytes(configuration);
  }
  return reference.name() == "parameters"
             ? engine::maximum_parameter_state_bytes(
                   configuration.model_configuration())
             : maximum_control_bytes;
}

ResetArtifacts execute_reset_neurons_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  validate_reset_neurons_request(request, configuration);
  require_training_payloads(request, inputs);
  // PROTOCOL-001 precedence: the request-local selection grammar, then the
  // artifact containers and the complete state/generation/lineage join, and
  // only then reset materialization.
  const auto coordinates =
      admit_reset_selection(training_input(inputs, "reset_selection"),
                            configuration.model_configuration());
  auto owner = load_training_parameters(configuration, inputs);
  const auto state =
      admit_producer_training_state(configuration, owner, inputs);
  // Admission above authenticates this unchanged initialization record and
  // its historical relationship to the complete current state.
  const auto &record = training_input(inputs, "initialization_record");
  const auto initialization = configuration::parse_initialization_record(
      record.bytes(), record.bytes().size(), record.reference().sha256());
  const auto &ledger = training_input(inputs, "neuron_reset_ledger");
  const std::string &current_generation =
      owner.parameter_registry().generation_identity().value();
  const optimizer::OptimizerResetRequest reset_request(
      coordinates, copy_bytes(ledger.bytes()),
      optimizer::OptimizerResetAuthorityValues(
          std::string(optimizer::reset_configuration_identity),
          configuration.configuration_sha256(), current_generation,
          initialization.parameter_seed_identity(), ledger.reference().sha256(),
          initialization.sha256(), request.sha256(), std::nullopt,
          ::kamerton::configuration::optimizer_reset_prng_semantics_id()));
  const EngineResetMaterial material(configuration, initialization,
                                     current_generation);
  require_device_route_capabilities(configuration.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
  backend::HipDeviceExecutor executor;
  const auto candidate = optimizer::reset_state_on_device(
      configuration, initialization, owner.parameter_registry(), state,
      reset_request, material, executor.optimizer_device_port());
  auto next =
      serialize_next_state(configuration, candidate.parameter_registry(),
                           candidate.state_and_ledger());
  if (!std::ranges::equal(next.ledger, candidate.generation_ledger_payload())) {
    throw std::logic_error(
        "the published ledger differs from the event's post-ledger bytes");
  }
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "neuron_reset_event") {
      outputs.emplace_back(declaration, copy_bytes(candidate.event_payload()));
    } else {
      outputs.emplace_back(declaration,
                           take_next_state_member(next, declaration.name()));
    }
  }
  return {
      .outputs = std::move(outputs),
      .source_configuration_sha256 =
          state.optimizer_state().configuration_sha256(),
  };
#else
  static_cast<void>(reset_request);
  static_cast<void>(material);
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

} // namespace kamerton::hip::runner::detail
