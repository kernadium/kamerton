#include "forward_internal.hpp"
#include "training/training_internal.hpp"

#include <utility>

namespace kamerton::hip::runner::detail {

void validate_dump_activations_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  static_cast<void>(workload(configuration));
  if (request.inputs().size() != 2U ||
      request.expected_outputs().size() != 1U) {
    usage("dump-activations requires cache/report and one cache output");
  }
  for (const auto &input : request.inputs()) {
    if (input.name() == "activation_cache_report") {
      require_protocol_json_role(
          input, "cache report requires the protocol JSON identity");
    } else {
      require_tensor_identity(input);
      if (input.name() != "activation_cache") {
        usage("dump-activations input roster differs");
      }
    }
  }
  const auto &output = request.expected_outputs().front();
  require_tensor_identity(output);
  if (output.name() != "activation_cache") {
    usage("dump-activations output must retain its cache role");
  }
}

ForwardArtifacts execute_dump_activations_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  validate_dump_activations_request(request, configuration);
  require_admitted_inputs(
      request, inputs,
      {
          .missing = "forward is missing an authenticated input payload",
          .count_mismatch =
              "dump-activations requires every authenticated input",
          .identity_mismatch =
              "dump-activations payload identity differs from its request",
      });
  auto admitted = authenticate_cache_artifact(request, inputs);
  const auto bytes = input_named(inputs, "activation_cache").bytes();
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  outputs.emplace_back(request.expected_outputs().front(),
                       std::vector<std::byte>(bytes.begin(), bytes.end()));
  // No native forward/backward owner is constructed. Exact bytes and the
  // original producer tuple survive; this invocation links its source report
  // via activation_cache_report rather than minting numerical provenance.
  return {
      .outputs = std::move(outputs),
      .snapshot = std::move(admitted.snapshot),
  };
}

} // namespace kamerton::hip::runner::detail
