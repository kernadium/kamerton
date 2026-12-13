#include "graph_request.hpp"

#include <optional>
#include <utility>

#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/engine/resident_prediction.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;

void validate_forward_sequence(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  static_cast<void>(protocol::forward_sequence_inputs(request));
  if (request.verb() != "forward" ||
      configuration.optimizer_configuration().has_value() ||
      workload(configuration).loss_identity().has_value() ||
      request.expected_outputs().size() != 1U ||
      request.expected_outputs().front().name() != "output" ||
      request.expected_outputs().front().contract_id() != tensor_contract ||
      request.expected_outputs().front().media_type() != tensor_media) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "forward sequence requires weights only and one final output");
  }
}

namespace {

class ResidentForwardSequenceBackend final : public ForwardSequenceBackend {
public:
  ResidentForwardSequenceBackend(
      const protocol::RunnerRequest &admitted,
      const configuration::AdmittedConfiguration &configuration,
      std::span<const artifacts::ArtifactPayload> inputs)
      : shape_(source_shape(configuration, "input")) {
    const auto roles = protocol::forward_sequence_inputs(admitted);
    batches_.reserve(roles.size());
    for (const auto role : roles) {
      const auto record = read_one_tensor(
          input_payload(inputs, role, tensor_contract, tensor_media), shape_,
          contracts::ElementDataType::binary32, "input");
      batches_.push_back(upload_binary32(record));
    }
    const auto &parameters =
        input_payload(inputs, "parameters", tensor_contract, tensor_media);
    weights_.emplace(engine::load_parameters(configuration, parameters.bytes(),
                                             parameters.reference().sha256()));
    static_cast<void>(admit_parameter_producer(inputs, *weights_));
    prediction_ = std::make_unique<engine::ResidentPredictionOwner>(
        *weights_, float_view(batches_.front(), shape_));
  }

  [[nodiscard]] std::uint64_t run_step(std::uint64_t step_index) override {
    last_output_.emplace(prediction_->predict(
        float_view(batches_[step_index % batches_.size()], shape_)));
    return prediction_->completed_forward_count();
  }

  [[nodiscard]] std::vector<std::byte> encode_final_output() const override {
    if (!last_output_.has_value()) {
      throw engine::EngineError(
          engine::EngineErrorCode::runtime_failure,
          "resident forward sequence has no completed output");
    }
    return tensor_bytes("output", last_output_->output());
  }

private:
  ::kamerton::configuration::TensorShape shape_;
  std::vector<backend::DeviceFloatStorage> batches_;
  std::optional<engine::InitializedEngine> weights_;
  std::unique_ptr<engine::ResidentPredictionOwner> prediction_;
  std::optional<engine::PredictionResult> last_output_;
};

class PreparedForwardSequenceImpl final : public PreparedForwardSequence {
public:
  PreparedForwardSequenceImpl(const protocol::RunnerRequest &admitted,
                              std::uint32_t limit,
                              std::unique_ptr<ForwardSequenceBackend> backend)
      : PreparedForwardSequence(limit), request_(admitted),
        backend_(std::move(backend)) {}

protected:
  [[nodiscard]] std::uint64_t run_step(std::uint64_t step_index) override {
    const std::uint64_t completed = backend_->run_step(step_index);
    if (completed != step_index + 1U) {
      throw engine::EngineError(
          engine::EngineErrorCode::runtime_failure,
          "resident forward completion differs from ordered work");
    }
    return completed;
  }

  [[nodiscard]] ExecutionResult
  publish_final_output(const std::uint64_t & /*final_output*/) override {
    std::vector<artifacts::ArtifactPayload> outputs;
    outputs.emplace_back(request_.expected_outputs().front(),
                         backend_->encode_final_output());
    return completed_result(request_, std::move(outputs));
  }

private:
  const protocol::RunnerRequest &request_;
  std::unique_ptr<ForwardSequenceBackend> backend_;
};

[[nodiscard]] std::uint32_t
admit_forward_sequence_limit(const protocol::RunnerRequest &request,
                             std::span<const artifacts::ArtifactPayload> inputs,
                             protocol::ForwardSequenceMode mode) {
  return protocol::forward_sequence_count(
      request,
      input_payload(inputs, protocol::forward_sequence_control_role,
                    protocol::engine_protocol_contract_id, "application/json")
          .bytes(),
      mode);
}

} // namespace

std::unique_ptr<PreparedForwardSequence> prepare_forward_sequence(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    protocol::ForwardSequenceMode mode) {
  validate_forward_sequence(request, configuration);
  require_input_binding(request, inputs);
  const std::uint32_t limit =
      admit_forward_sequence_limit(request, inputs, mode);
  auto backend = std::make_unique<ResidentForwardSequenceBackend>(
      request, configuration, inputs);
  return std::make_unique<PreparedForwardSequenceImpl>(request, limit,
                                                       std::move(backend));
}

std::unique_ptr<PreparedForwardSequence> prepare_forward_sequence_with_backend(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs,
    std::unique_ptr<ForwardSequenceBackend> backend,
    protocol::ForwardSequenceMode mode) {
  validate_forward_sequence(request, configuration);
  require_input_binding(request, inputs);
  if (!backend) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "forward sequence backend is required");
  }
  const std::uint32_t limit =
      admit_forward_sequence_limit(request, inputs, mode);
  return std::make_unique<PreparedForwardSequenceImpl>(request, limit,
                                                       std::move(backend));
}

ExecutionResult forward_sequence_request(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs) {
  return prepare_forward_sequence(request, configuration, inputs)->finish_all();
}

} // namespace kamerton::kokkos::runner::detail
