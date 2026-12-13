#include "capability/capability_route.hpp"
#include "forward_internal.hpp"
#include "training/training_internal.hpp"

#include <string_view>

namespace kamerton::hip::runner::detail {

void validate_cached_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  if (!workload(configuration).loss_identity().has_value() ||
      request.inputs().size() != 4U ||
      request.expected_outputs().size() != 2U) {
    usage("cached backward requires parameters/cache/report/target and two "
          "outputs");
  }
  for (const auto &input : request.inputs()) {
    if (input.name() == "activation_cache_report") {
      require_protocol_json_role(
          input, "cache producer report must use the protocol JSON identity");
    } else {
      require_tensor_identity(input);
      if (input.name() != "parameters" && input.name() != "activation_cache" &&
          input.name() != "target") {
        usage("cached backward input roster contains an unexpected role");
      }
    }
  }
  for (const auto &output : request.expected_outputs()) {
    require_tensor_identity(output);
    if (output.name() != "backward_output" &&
        output.name() != "gradient_snapshot") {
      usage("cached backward output roster contains an unexpected role");
    }
  }
  require_hipblaslt_backward_widths(configuration.model_configuration());
}

BackwardArtifacts execute_cached_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  validate_cached_backward_request(request, configuration);
  require_admitted_inputs(
      request, inputs,
      {
          .missing = "forward is missing an authenticated input payload",
          .count_mismatch =
              "cached backward requires every authenticated input payload",
          .identity_mismatch =
              "cached backward payload identity differs from its request",
      });
  require_device_route_capabilities(configuration.execution_configuration());
  const auto &parameters = input_named(inputs, "parameters");
  auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                       parameters.reference().sha256());
  // Target decoding precedes numerical consumption. Native backward validates
  // target shape/class and preserves its one-use authority on prevalidation
  // refusal.
  static_cast<void>(read_target(configuration, input_named(inputs, "target")));
  const auto admitted = admit_activation_cache(request, inputs, owner);
#ifdef KAMERTON_HAS_HIP_DEVICE
  return execute_device_backward(request, configuration, inputs, owner,
                                 &admitted);
#else
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

} // namespace kamerton::hip::runner::detail
