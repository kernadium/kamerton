#pragma once

#include <memory>

#include "../producer/producer_report.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/kokkos/engine/resident_prediction.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner::detail {

struct GraphSources final {
  ::kamerton::configuration::TensorShape input_shape;
  ::kamerton::configuration::TensorShape target_shape;
  backend::DeviceFloatStorage input;
  std::variant<backend::DeviceFloatStorage, backend::DeviceUInt32Storage>
      target;
  [[nodiscard]] backend::DeviceTensorView input_view() const;
  [[nodiscard]] engine::GraphTarget target_view() const;
};

/** Step backend seam for Kokkos PreparedForwardSequence; used by shipping
 * resident inference and the host delayed-completion session controls. */
class ForwardSequenceBackend {
public:
  virtual ~ForwardSequenceBackend() = default;
  ForwardSequenceBackend(const ForwardSequenceBackend &) = delete;
  ForwardSequenceBackend &operator=(const ForwardSequenceBackend &) = delete;
  ForwardSequenceBackend(ForwardSequenceBackend &&) = delete;
  ForwardSequenceBackend &operator=(ForwardSequenceBackend &&) = delete;

  [[nodiscard]] virtual std::uint64_t run_step(std::uint64_t step_index) = 0;
  [[nodiscard]] virtual std::vector<std::byte> encode_final_output() const = 0;

protected:
  ForwardSequenceBackend() = default;
};

/** One ordinary fixed-route sequence, shared by the file and pipe hosts.
 * The request/configuration and initialized Kokkos context must outlive it. */
using PreparedForwardSequence =
    ::kamerton::runner::PreparedForwardSequenceOwner<
        ExecutionResult, std::uint64_t, RunnerError,
        RunnerErrorCode::invalid_operation_shape>;

[[nodiscard]] std::unique_ptr<PreparedForwardSequence> prepare_forward_sequence(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    contracts::protocol::ForwardSequenceMode mode =
        contracts::protocol::ForwardSequenceMode::exact);

/** Prepare a forward sequence with an injected ForwardSequenceBackend; used by
 * the host delayed-completion session controls. */
[[nodiscard]] std::unique_ptr<PreparedForwardSequence>
prepare_forward_sequence_with_backend(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    std::unique_ptr<ForwardSequenceBackend> backend,
    contracts::protocol::ForwardSequenceMode mode =
        contracts::protocol::ForwardSequenceMode::exact);

[[nodiscard]] const configuration::WorkloadConfiguration &
workload(const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ::kamerton::configuration::TensorShape
source_shape(const configuration::AdmittedConfiguration &configuration,
             std::string_view name);
void validate_graph_request(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
void validate_forward_sequence(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ConfiguredRequestHandler forward_sequence_request;
[[nodiscard]] GraphSources
read_graph_sources(const configuration::AdmittedConfiguration &configuration,
                   std::span<const artifacts::ArtifactPayload> inputs,
                   bool need_input, bool need_target);
[[nodiscard]] GraphSources
read_training_sources(const configuration::AdmittedConfiguration &configuration,
                      const artifacts::ArtifactPayload &input,
                      const artifacts::ArtifactPayload &target);
[[nodiscard]] std::vector<artifacts::ArtifactPayload>
backward_payloads(const contracts::protocol::RunnerRequest &request,
                  const engine::GraphBackwardResult &computed);

/** Shared inputs for running backward, encoding payloads, and recording
 * gradient-snapshot provenance across backward and backward-from-cache. */
struct BackwardCompletionContext final {
  const contracts::protocol::RunnerRequest *request = nullptr;
  engine::InitializedEngine *owner = nullptr;
  const engine::GraphForwardResult *forward = nullptr;
  const GraphSources *sources = nullptr;
  contracts::protocol::ContentIdentity input;
  contracts::protocol::ContentIdentity target;
  JsonValue producer;
};

[[nodiscard]] ExecutionResult
finish_backward_request(BackwardCompletionContext context);
[[nodiscard]] ConfiguredRequestHandler graph_request;
[[nodiscard]] ConfiguredRequestHandler cached_backward_request;

} // namespace kamerton::kokkos::runner::detail
