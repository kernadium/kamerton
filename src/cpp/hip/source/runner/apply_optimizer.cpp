#include "capability/capability_route.hpp"
#include "training/training_internal.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string_view>

#ifdef KAMERTON_HAS_HIP_DEVICE
#include "../backend/hip_device/hip_device_executor.hpp"
#include "../backend/optimizer_device/optimizer_device_port.hpp"
#include "../optimizer/device/device_step.hpp"
#endif

namespace kamerton::hip::runner::detail {
namespace {

#ifdef KAMERTON_HAS_HIP_DEVICE
[[nodiscard]] optimizer::device_port::DeviceView
upload_binary32(optimizer::device_port::OptimizerDevicePort &port,
                std::span<const float> values) {
  return port.upload_authenticated_state_view(
      {
          .element = optimizer::device_port::StorageElement::binary32,
          .element_count = values.size(),
      },
      std::as_bytes(values));
}
#endif

} // namespace

void validate_apply_optimizer_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  const auto &workload = configuration.workload_configuration();
  if (!workload.has_value() || !workload->loss_identity().has_value() ||
      !configuration.optimizer_configuration().has_value() ||
      request.expected_outputs().size() != 4U) {
    usage("apply-optimizer requires the originating loss, optimizer and four "
          "next-state outputs");
  }
  constexpr auto required_roles = std::to_array<std::string_view>({
      "parameters",
      "optimizer_state",
      "optimizer_state_tensorpack",
      "neuron_reset_ledger",
      "initialization_record",
      "freeze_selection",
      "gradient_snapshot",
      "gradient_snapshot_report",
  });
  for (const auto role : required_roles) {
    if (std::ranges::find(
            request.inputs(), role,
            &::kamerton::contracts::protocol::ArtifactReference::name) ==
        request.inputs().end()) {
      usage(
          "apply-optimizer is missing a required state or gradient authority");
    }
  }
  const bool has_reset =
      std::ranges::find(
          request.inputs(), "last_reset_event",
          &::kamerton::contracts::protocol::ArtifactReference::name) !=
      request.inputs().end();
  if (request.inputs().size() !=
      required_roles.size() + static_cast<std::size_t>(has_reset)) {
    usage("apply-optimizer accepts only complete state, gradient and optional "
          "reset authority");
  }
  constexpr std::string_view role_error =
      "apply-optimizer artifact format differs from its declared role";
  validate_request_role_inventories(
      request,
      [](std::string_view name) -> std::optional<std::string_view> {
        if (name == "gradient_snapshot") {
          return tensor_contract_id;
        }
        if (name == "gradient_snapshot_report") {
          return ::kamerton::contracts::protocol::engine_protocol_contract_id;
        }
        return shared_training_input_contract(name, "freeze_selection");
      },
      {
          .unexpected_role = "apply-optimizer accepts only complete state, "
                             "gradient and optional reset authority",
          .role_error = role_error,
      },
      next_state_output_contract,
      "apply-optimizer cannot publish a graph output or undeclared state "
      "member");
}

ApplyArtifacts execute_apply_optimizer_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto [freeze, owner] = admit_validated_freeze_and_parameters(
      request, configuration, inputs, validate_apply_optimizer_request);
  const auto snapshot = admit_gradient_snapshot(request, inputs, owner);
  const auto source = admit_snapshot_training_state(
      configuration, owner.parameter_registry(), inputs);
  const auto candidate =
      apply_optimizer_snapshot(configuration, owner.parameter_registry(),
                               snapshot, source.optimizer_state(), freeze);
  return publish_next_state(request, configuration,
                            candidate.parameter_registry(), source,
                            candidate.optimizer_state());
}

optimizer::OptimizerStepCandidate apply_optimizer_snapshot(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const AdmittedGradientSnapshot &snapshot,
    const optimizer::OptimizerState &state,
    const optimizer::OptimizerFreezeSelection &freeze) {
  require_device_route_capabilities(configuration.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
  backend::HipDeviceExecutor executor;
  auto &port = executor.optimizer_device_port();
  optimizer::DeviceParameterGradientViews views;
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    views.parameters.push_back(
        upload_binary32(port, parameters.entries()[index].tensor().values()));
    views.gradients.push_back(upload_binary32(
        port, snapshot.gradients.entries()[index].tensor().values()));
  }
  const auto resident =
      optimizer::admit_state_on_device(configuration, parameters, state, port);
  const auto frozen = optimizer::admit_freeze_selection_on_device(
      configuration.model_configuration(), freeze, port);
  const auto candidate = optimizer::apply_step_on_device(
      configuration, views, resident, frozen, port);
  return optimizer::publish_device_step(configuration, snapshot.content,
                                        parameters, state, freeze, candidate,
                                        port);
#else
  static_cast<void>(parameters);
  static_cast<void>(snapshot);
  static_cast<void>(state);
  static_cast<void>(freeze);
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

} // namespace kamerton::hip::runner::detail
