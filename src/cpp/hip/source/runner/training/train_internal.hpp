#pragma once

#include <functional>
#include <memory>

#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "kamerton/runner/train_session_cursor.hpp"
#include "training_internal.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include "../../backend/optimizer_device/optimizer_device_port.hpp"
#endif

namespace kamerton::hip::runner::detail {

struct TrainingMaterializationBytes final {
  std::uint64_t host;
  std::uint64_t device;
};

[[nodiscard]] TrainingMaterializationBytes training_materialization_bytes(
    const configuration::AdmittedConfiguration &configuration);
void require_training_host_materialization(
    const configuration::AdmittedConfiguration &configuration,
    const std::optional<engine::capacity::MaterializationLimit> &limit);

using TrainStep = ::kamerton::runner::OrderedTrainStep;

void validate_train_shape(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    ::kamerton::runner::TrainInvocationMode mode);

/** Ordinary file and pipe hosts execute the same admitted train prefix.
 * Initial source records are loaded once; finish alone serializes final state.
 */
using PreparedTrain = ::kamerton::runner::PreparedTrainOwner<TrainArtifacts>;

[[nodiscard]] std::unique_ptr<PreparedTrain>
prepare_train(const ::kamerton::contracts::protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
              ::kamerton::runner::TrainSchedule schedule);

#ifdef KAMERTON_HAS_HIP_DEVICE
void require_training_capacity(
    const configuration::AdmittedConfiguration &configuration,
    const backend::HipDeviceExecutor &executor,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit);

/** Existing OFFLOAD control observations around each actual graph+optimizer
 * step; source admission and final publication lie outside these brackets. */
struct DeviceTrainTransferRecord final {
  backend::DeviceTransferLedger optimizer_before;
  backend::DeviceTransferLedger optimizer_after;
  backend::DeviceTransferLedger graph_before;
  backend::DeviceTransferLedger graph_after;
};

struct DeviceTrainSequence final {
  optimizer::OptimizerStepCandidate candidate;
  JsonValue::Array records;
  std::vector<DeviceTrainTransferRecord> transfers;
};

/** Pre-admitted K-pair inputs and shared cursor bound once to a cyclic
 * ResidentTrainOwner before READY. */
struct ResidentCyclicBinding final {
  std::span<const ::kamerton::artifacts::ArtifactPayload> inputs;
  std::span<const TrainStep> steps;
  std::reference_wrapper<::kamerton::runner::TrainSessionCursor> cursor;
};

/** One admitted training lifetime. The immutable host admission records are
 * borrowed and must outlive this owner; all advancing parameters, moments and
 * graph workspace stay on its executor. run performs fresh ordered work and
 * publish is the only full-state readback boundary. A failed run retires the
 * owner, so no partially completed chunk can later be published as success. */
class ResidentTrainOwner final {
public:
  ResidentTrainOwner(const configuration::AdmittedConfiguration &configuration,
                     const engine::InitializedEngine &owner,
                     const optimizer::OptimizerState &state,
                     const optimizer::OptimizerFreezeSelection &selection,
                     backend::HipDeviceExecutor *executor = nullptr);
  /** Construct a cyclic resident owner pre-decoding all K pairs once before
   * READY so cyclic RUNs perform zero per-step TensorPack parsing or host loss
   * downloads. */
  ResidentTrainOwner(const configuration::AdmittedConfiguration &configuration,
                     const engine::InitializedEngine &owner,
                     const optimizer::OptimizerState &state,
                     const optimizer::OptimizerFreezeSelection &selection,
                     ResidentCyclicBinding binding,
                     backend::HipDeviceExecutor *executor = nullptr);
  ~ResidentTrainOwner();
  ResidentTrainOwner(const ResidentTrainOwner &) = delete;
  ResidentTrainOwner &operator=(const ResidentTrainOwner &) = delete;
  ResidentTrainOwner(ResidentTrainOwner &&) noexcept;
  ResidentTrainOwner &operator=(ResidentTrainOwner &&) noexcept;

  void run(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
           std::span<const TrainStep> steps);
  void run_cyclic(std::uint32_t count);
  /** No target or optimizer work: freshly execute prediction against this
   * owner's current masters, including every completed unpublished update. */
  [[nodiscard]] engine::GraphOutput
  predict(const dtypes::TensorView<float> &input);
  [[nodiscard]] DeviceTrainSequence publish();
  [[nodiscard]] std::uint64_t completed_forward_count() const noexcept;

private:
  class State;
  std::unique_ptr<State> state_;
};

[[nodiscard]] DeviceTrainSequence execute_device_train_sequence(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    const optimizer::OptimizerState &state,
    const optimizer::OptimizerFreezeSelection &selection,
    std::span<const TrainStep> steps,
    backend::HipDeviceExecutor *executor = nullptr);
#endif

} // namespace kamerton::hip::runner::detail
