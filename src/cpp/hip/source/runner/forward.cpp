#include "capability/capability_route.hpp"
#include "forward_internal.hpp"
#include "forward_sequence.hpp"
#include "runner_internal.hpp"
#include "training/training_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#ifdef KAMERTON_HAS_HIP_DEVICE
#include <utility>

#include "../backend/hip_device/hip_device_executor.hpp"
#include "../backend/optimizer_device/optimizer_device_port.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"
#endif

namespace kamerton::hip::runner::detail {

const ::kamerton::artifacts::ArtifactPayload *find_input_payload(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::string_view name) {
  const auto found = std::ranges::find_if(inputs, [&](const auto &input) {
    return input.reference().name() == name;
  });
  return found == inputs.end() ? nullptr : &*found;
}

void require_admitted_inputs(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const AdmittedInputMessages &messages) {
  if (inputs.size() != request.inputs().size()) {
    usage(messages.count_mismatch);
  }
  for (const auto &reference : request.inputs()) {
    const auto *found = find_input_payload(inputs, reference.name());
    if (found == nullptr) {
      usage(messages.missing);
    }
    if (found->reference() != reference) {
      usage(messages.identity_mismatch);
    }
  }
}

inline namespace tensor_io_internal {

[[nodiscard]] const configuration::WorkloadConfiguration &
workload(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.workload_configuration().has_value()) {
    usage("forward requires a nonnull workload");
  }
  return *configuration.workload_configuration();
}

[[nodiscard]] ::kamerton::configuration::TensorShape
source_shape(const configuration::AdmittedConfiguration &configuration,
             std::string_view name) {
  return ::kamerton::artifacts::graph_source_tensor_shape(
      workload(configuration), configuration.model_configuration(), name);
}

[[nodiscard]] tensorpack::ResourceBudget
one_tensor_budget(std::string_view name,
                  const ::kamerton::configuration::TensorShape &shape,
                  std::uint64_t element_bytes) {
  return ::kamerton::tensorpack::single_tensor_pack_budget(
      name, shape, element_bytes, wire::checked_add, wire::checked_multiply);
}

[[nodiscard]] const ::kamerton::artifacts::ArtifactPayload &
input_named(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
            std::string_view name) {
  return require_input_payload(
      inputs, {
                  .name = name,
                  .missing_message =
                      "forward is missing an authenticated input payload",
              });
}

engine::InitializedEngine load_graph_parameters(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const std::string count_message =
      request.verb() + " requires every authenticated input payload";
  const std::string mismatch_message =
      request.verb() + " payload identity differs from its request";
  require_admitted_inputs(
      request, inputs,
      {
          .missing = "forward is missing an authenticated input payload",
          .count_mismatch = count_message,
          .identity_mismatch = mismatch_message,
      });
  const auto &parameters = input_named(inputs, "parameters");
  auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                       parameters.reference().sha256());
  admit_parameter_state_report(inputs, owner);
  return owner;
}

[[nodiscard]] std::vector<std::byte>
encode_records(std::span<const tensorpack::TensorRecord> records) {
  if (records.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw tensorpack::TensorPackFormatError(
        "output record count exceeds uint32");
  }
  std::uint64_t maximum_file = wire::file_header_size;
  std::uint64_t payload_bytes = 0U;
  for (const auto &record : records) {
    const auto shape = ::kamerton::configuration::TensorShape(record.shape());
    const auto metadata = wire::checked_add(
        wire::record_header_size + wire::alignment - 1U,
        wire::checked_add(record.name().size(),
                          wire::checked_multiply(shape.rank(), 8U)));
    maximum_file = wire::checked_add(
        maximum_file, wire::checked_add(metadata, record.payload().size()));
    payload_bytes = wire::checked_add(payload_bytes, record.payload().size());
  }
  return tensorpack::write_tensor_pack(
      records,
      {
          .maximum_file_bytes = maximum_file,
          .maximum_tensor_count = static_cast<std::uint32_t>(records.size()),
          .maximum_total_payload_bytes = payload_bytes,
      });
}

} // namespace tensor_io_internal

namespace {

[[nodiscard]] bool
declares_output(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::string_view name) {
  return std::ranges::find(
             request.expected_outputs(), name,
             &::kamerton::contracts::protocol::OutputDeclaration::name) !=
         request.expected_outputs().end();
}

} // namespace

void validate_forward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  if (is_forward_sequence(request)) {
    validate_forward_sequence(request, configuration);
    return;
  }
  const auto &work = workload(configuration);
  const bool loss = declares_output(request, "loss");
  if (loss && !work.loss_identity().has_value()) {
    usage("forward loss requires a configured loss identity");
  }
  const auto authorities = optional_authority_input_count(request);
  if (request.inputs().size() != (loss ? 3U : 2U) + authorities ||
      request.expected_outputs().size() !=
          (loss ? 2U : 1U) +
              (declares_output(request, "activation_cache") ? 1U : 0U)) {
    usage("forward requires parameters/input and target exactly with loss");
  }
  for (const auto &input : request.inputs()) {
    if (input.name() == "parameter_state_report" ||
        input.name() == "last_reset_event") {
      require_protocol_json_role(
          input,
          "forward producer authority requires the protocol JSON format");
      continue;
    }
    require_tensor_identity(input);
    if (input.name() != "input" && input.name() != "parameters" &&
        !(loss && input.name() == "target")) {
      usage("forward input inventory contains an unexpected role");
    }
  }
  for (const auto &output : request.expected_outputs()) {
    require_tensor_identity(output);
    if (output.name() != "output" && output.name() != "activation_cache" &&
        !(loss && output.name() == "loss")) {
      usage("forward output inventory disagrees with the workload loss");
    }
  }
}

std::uint64_t forward_input_limit(
    const configuration::AdmittedConfiguration &configuration,
    const ::kamerton::contracts::protocol::ArtifactReference &reference) {
  if (reference.name() == "parameters") {
    return engine::maximum_parameter_state_bytes(
        configuration.model_configuration());
  }
  const std::string_view name(reference.name());
  const auto role =
      name.starts_with("step_") ? std::string_view("input") : name;
  return one_tensor_budget(role, source_shape(configuration, role), 4U)
      .maximum_file_bytes;
}

ForwardArtifacts execute_forward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  validate_forward_request(request, configuration);
  if (is_forward_sequence(request)) {
    static_cast<void>(forward_sequence_count(
        request, input_named(inputs, forward_control_role)));
  }
  const auto owner = load_graph_parameters(request, configuration, inputs);
  if (is_forward_sequence(request)) {
    return execute_forward_sequence(request, configuration, inputs, owner);
  }
  const auto input = read_source<float>(input_named(inputs, "input"), "input",
                                        source_shape(configuration, "input"));
  std::optional<SourceTarget> target_values;
  std::optional<engine::GraphTarget> target_view;
  if (declares_output(request, "loss")) {
    target_values.emplace(
        read_target(configuration, input_named(inputs, "target")));
    target_view.emplace(std::visit(
        [](const auto &values) -> engine::GraphTarget { return values.view(); },
        *target_values));
  }
  require_device_route_capabilities(owner.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
  const auto computed =
      compute_device_forward(owner, input.view(), target_view,
                             declares_output(request, "activation_cache"));
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  std::optional<JsonValue> snapshot;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "output") {
      outputs.emplace_back(declaration, std::visit(
                                            [](const auto &tensor) {
                                              return encode_output("output",
                                                                   tensor);
                                            },
                                            computed.prediction));
    } else if (declaration.name() == "activation_cache") {
      outputs.emplace_back(declaration, encode_records(computed.cache_records));
      snapshot.emplace(activation_cache_snapshot_identity(
          request, owner.parameter_registry(), outputs.back(),
          producer_identity()));
    } else if (computed.loss.has_value()) {
      outputs.emplace_back(declaration, encode_output("loss", *computed.loss));
    }
  }
  return {.outputs = std::move(outputs), .snapshot = std::move(snapshot)};
#else
  static_cast<void>(input);
  static_cast<void>(target_view);
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

} // namespace kamerton::hip::runner::detail
