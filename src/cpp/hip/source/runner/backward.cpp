#include "capability/capability_route.hpp"
#include "forward_internal.hpp"
#include "runner_internal.hpp"
#include "training/training_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::runner::detail {

bool backward_has_unimplemented_features(
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  // Diagnostic capture remains unimplemented on the GPU execution route.
  return std::ranges::any_of(request.inputs(),
                             [](const auto &input) {
                               return input.name() ==
                                      "diagnostic_capture_selection";
                             }) ||
         std::ranges::any_of(request.expected_outputs(),
                             [](const auto &output) {
                               return output.name() == "diagnostic_capture";
                             });
}

void require_hipblaslt_backward_widths(
    const configuration::ModelConfiguration &model) {
  constexpr std::int32_t minimum_width = 8;
  if (model.input_width() < minimum_width ||
      model.model_width() < minimum_width ||
      model.intermediate_width() < minimum_width) {
    usage("hipBLASLt on gfx1151 requires input_width, model_width, and "
          "intermediate_width >= 8 for backward and training FP32-store "
          "weight-gradient products (got input_width=" +
          std::to_string(model.input_width()) +
          ", model_width=" + std::to_string(model.model_width()) +
          ", intermediate_width=" + std::to_string(model.intermediate_width()) +
          ")");
  }
}

void validate_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  const auto optional = optional_authority_input_count(request);
  if (!workload(configuration).loss_identity().has_value() ||
      request.inputs().size() != 3U + optional ||
      request.expected_outputs().size() != 2U) {
    usage(
        "backward requires parameters, input, target, a loss and both outputs");
  }
  for (const auto &input : request.inputs()) {
    if (input.name() == "parameter_state_report" ||
        input.name() == "last_reset_event") {
      require_protocol_json_role(
          input, "backward producer authority requires the protocol JSON "
                 "format");
      continue;
    }
    require_tensor_identity(input);
    if (input.name() != "input" && input.name() != "parameters" &&
        input.name() != "target") {
      usage("backward input inventory contains an unexpected role");
    }
  }
  for (const auto &output : request.expected_outputs()) {
    require_tensor_identity(output);
    if (output.name() != "backward_output" &&
        output.name() != "gradient_snapshot") {
      usage(
          "backward output inventory is incomplete or has an unexpected role");
    }
  }
  require_hipblaslt_backward_widths(configuration.model_configuration());
}

inline namespace forward_internal {

/** The original authenticated target in the configured loss's source type. */
[[nodiscard]] SourceTarget
read_target(const configuration::AdmittedConfiguration &configuration,
            const ::kamerton::artifacts::ArtifactPayload &target) {
  const auto shape = source_shape(configuration, "target");
  return workload(configuration).loss_identity() ==
                 configuration::LossIdentity::mean_squared_error
             ? SourceTarget(read_source<float>(target, "target", shape))
             : SourceTarget(
                   read_source<std::uint32_t>(target, "target", shape));
}

} // namespace forward_internal

std::uint64_t
graph_source_limit(const configuration::AdmittedConfiguration &configuration,
                   std::string_view record_name) {
  return one_tensor_budget(record_name,
                           source_shape(configuration, record_name), 4U)
      .maximum_file_bytes;
}

BackwardArtifacts execute_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  validate_backward_request(request, configuration);
  const auto owner = load_graph_parameters(request, configuration, inputs);
  require_device_route_capabilities(owner.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
  return execute_device_backward(request, configuration, inputs, owner);
#else
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

} // namespace kamerton::hip::runner::detail
