#pragma once

#include <memory>

#include "forward_internal.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::hip::runner::detail {

/** One admitted ordinary forward sequence, used by both file and pipe hosts.
 * Request/configuration/weights remain borrowed for this prepared lifetime. */
using PreparedForwardSequence =
    ::kamerton::runner::PreparedForwardSequenceOwner<
        ForwardArtifacts, engine::GraphOutput, RunnerError,
        RunnerErrorCode::invalid_operation_shape>;

/** Predictor seam used by shipping HIP forward sequences and the
 * delayed-completion session controls. */
class ForwardStepPredictor {
public:
  virtual ~ForwardStepPredictor() = default;
  ForwardStepPredictor(const ForwardStepPredictor &) = delete;
  ForwardStepPredictor &operator=(const ForwardStepPredictor &) = delete;
  ForwardStepPredictor(ForwardStepPredictor &&) = delete;
  ForwardStepPredictor &operator=(ForwardStepPredictor &&) = delete;

  [[nodiscard]] virtual engine::GraphOutput
  predict(const dtypes::TensorView<float> &input) = 0;
  [[nodiscard]] virtual std::uint64_t
  completed_forward_count() const noexcept = 0;

protected:
  ForwardStepPredictor() = default;
};

[[nodiscard]] std::unique_ptr<PreparedForwardSequence> prepare_forward_sequence(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &weights,
    ::kamerton::contracts::protocol::ForwardSequenceMode mode =
        ::kamerton::contracts::protocol::ForwardSequenceMode::exact);

/** Prepare a forward sequence with an injected ForwardStepPredictor; used by
 * the delayed-completion session controls to exercise completion ordering. */
[[nodiscard]] std::unique_ptr<PreparedForwardSequence>
prepare_forward_sequence_with_predictor(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::unique_ptr<ForwardStepPredictor> predictor,
    ::kamerton::contracts::protocol::ForwardSequenceMode mode =
        ::kamerton::contracts::protocol::ForwardSequenceMode::exact);

inline constexpr std::string_view forward_control_role =
    ::kamerton::contracts::protocol::forward_sequence_control_role;
inline constexpr std::string_view forward_control_schema =
    ::kamerton::contracts::protocol::forward_sequence_control_schema;
// Conservative training-derived allowance: 4096 is MEAS's retained-file limit,
// six are shared training input files, and two are input/target files per step.
// Reused for inference K without claiming this is its tight file count or a
// mathematical forward-count limit.
inline constexpr std::uint32_t maximum_forward_inputs =
    ::kamerton::contracts::protocol::maximum_forward_sequence_inputs;

[[nodiscard]] std::uint32_t forward_sequence_count(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const ::kamerton::artifacts::ArtifactPayload &control,
    ::kamerton::contracts::protocol::ForwardSequenceMode mode =
        ::kamerton::contracts::protocol::ForwardSequenceMode::exact);

[[nodiscard]] bool is_forward_sequence(
    const ::kamerton::contracts::protocol::RunnerRequest &request);
void validate_forward_sequence(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ForwardArtifacts execute_forward_sequence(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &weights);

} // namespace kamerton::hip::runner::detail
