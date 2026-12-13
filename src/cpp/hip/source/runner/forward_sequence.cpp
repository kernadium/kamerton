#include "forward_sequence.hpp"

#include <stdexcept>

#include "capability/capability_route.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#ifdef KAMERTON_HAS_HIP_DEVICE
#include "kamerton/hip/engine/resident_prediction.hpp"
#endif

namespace kamerton::hip::runner::detail {
namespace {
namespace protocol = ::kamerton::contracts::protocol;

std::vector<std::string_view>
ordered_inputs(const protocol::RunnerRequest &request) {
  try {
    return protocol::forward_sequence_inputs(request);
  } catch (const protocol::ProtocolError &error) {
    usage(error.what());
  }
}
} // namespace

bool is_forward_sequence(const protocol::RunnerRequest &request) {
  return protocol::has_forward_sequence_inputs(request);
}

std::uint32_t
forward_sequence_count(const protocol::RunnerRequest &request,
                       const ::kamerton::artifacts::ArtifactPayload &control,
                       protocol::ForwardSequenceMode mode) {
  try {
    return protocol::forward_sequence_count(request, control.bytes(), mode);
  } catch (const protocol::ProtocolError &error) {
    usage(std::string("forward sequence control: ") + error.what());
  }
}

void validate_forward_sequence(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  static_cast<void>(ordered_inputs(request));
  if (configuration.optimizer_configuration().has_value() ||
      workload(configuration).loss_identity().has_value() ||
      request.expected_outputs().size() != 1U ||
      request.expected_outputs().front().name() != "output") {
    usage("forward sequence requires weights only and one final output");
  }
  require_tensor_identity(request.expected_outputs().front());
}

namespace {

[[nodiscard]] std::vector<dtypes::OwnedTensor<float>> read_sequence_batches(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto roles = ordered_inputs(request);
  std::vector<dtypes::OwnedTensor<float>> batches;
  batches.reserve(roles.size());
  for (const auto role : roles) {
    batches.push_back(read_source<float>(input_named(inputs, role), "input",
                                         source_shape(configuration, "input")));
  }
  return batches;
}

#ifdef KAMERTON_HAS_HIP_DEVICE
class ResidentForwardStepPredictor final : public ForwardStepPredictor {
public:
  ResidentForwardStepPredictor(const engine::InitializedEngine &weights,
                               const dtypes::TensorView<float> &example)
      : owner_(weights, example) {}

  [[nodiscard]] engine::GraphOutput
  predict(const dtypes::TensorView<float> &input) override {
    return owner_.predict(input);
  }

  [[nodiscard]] std::uint64_t
  completed_forward_count() const noexcept override {
    return owner_.completed_forward_count();
  }

private:
  engine::ResidentPredictionOwner owner_;
};
#endif

class PreparedForwardSequenceImpl final : public PreparedForwardSequence {
public:
  PreparedForwardSequenceImpl(const protocol::RunnerRequest &admitted_request,
                              std::uint32_t limit,
                              std::vector<dtypes::OwnedTensor<float>> batches,
                              std::unique_ptr<ForwardStepPredictor> predictor)
      : PreparedForwardSequence(limit), request_(admitted_request),
        batches_(std::move(batches)), predictor_(std::move(predictor)) {}

protected:
  [[nodiscard]] engine::GraphOutput
  run_step(std::uint64_t step_index) override {
    auto output =
        predictor_->predict(batches_[step_index % batches_.size()].view());
    if (predictor_->completed_forward_count() != step_index + 1U) {
      throw std::logic_error(
          "resident forward count differs from ordered work");
    }
    return output;
  }

  [[nodiscard]] ForwardArtifacts
  publish_final_output(const engine::GraphOutput &final_output) override {
    const auto &declaration = request_.expected_outputs().front();
    std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
    outputs.emplace_back(
        declaration,
        std::visit(
            [](const auto &tensor) { return encode_output("output", tensor); },
            final_output));
    return {.outputs = std::move(outputs), .snapshot = std::nullopt};
  }

private:
  const protocol::RunnerRequest &request_;
  std::vector<dtypes::OwnedTensor<float>> batches_;
  std::unique_ptr<ForwardStepPredictor> predictor_;
};

} // namespace

std::unique_ptr<PreparedForwardSequence> prepare_forward_sequence(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &weights,
    protocol::ForwardSequenceMode mode) {
  validate_forward_sequence(request, configuration);
  const std::uint32_t limit = forward_sequence_count(
      request, input_named(inputs, forward_control_role), mode);
#ifdef KAMERTON_HAS_HIP_DEVICE
  auto batches = read_sequence_batches(request, configuration, inputs);
  require_device_route_capabilities(weights.execution_configuration());
  auto predictor = std::make_unique<ResidentForwardStepPredictor>(
      weights, batches.front().view());
  return std::make_unique<PreparedForwardSequenceImpl>(
      request, limit, std::move(batches), std::move(predictor));
#else
  static_cast<void>(limit);
  static_cast<void>(read_sequence_batches(request, configuration, inputs));
  require_device_route_capabilities(weights.execution_configuration());
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

std::unique_ptr<PreparedForwardSequence>
prepare_forward_sequence_with_predictor(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::unique_ptr<ForwardStepPredictor> predictor,
    protocol::ForwardSequenceMode mode) {
  validate_forward_sequence(request, configuration);
  if (!predictor) {
    throw std::invalid_argument("forward step predictor is required");
  }
  const std::uint32_t limit = forward_sequence_count(
      request, input_named(inputs, forward_control_role), mode);
  auto batches = read_sequence_batches(request, configuration, inputs);
  return std::make_unique<PreparedForwardSequenceImpl>(
      request, limit, std::move(batches), std::move(predictor));
}

ForwardArtifacts execute_forward_sequence(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &weights) {
  return prepare_forward_sequence(request, configuration, inputs, weights)
      ->finish_all();
}

} // namespace kamerton::hip::runner::detail
