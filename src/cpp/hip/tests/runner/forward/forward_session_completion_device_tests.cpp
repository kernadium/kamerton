#include "doctest/doctest.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../training/hip_session_completion_support.hpp"
#include "../training/train_test_support.hpp"
#include "kamerton/dtypes/finite_validation.hpp"

namespace {
using namespace kamerton::hip::runner::session_completion_support;
namespace backend_detail = kamerton::hip::backend::detail;
namespace engine = kamerton::hip::engine;
namespace training = runner::train_step_test_support;
namespace train_support = runner::train_test_support;

struct HipReadbackGatePolicy final {
  using Context = session_support::GatedHookState;

  [[nodiscard]] static std::atomic<backend_detail::StreamCompletionWait> &
  slot() noexcept {
    return backend_detail::stream_completion_wait_slot();
  }

  static void wait(hipStream_t stream, backend_detail::StreamWaitKind kind,
                   backend_detail::DirectStreamWait direct) {
    auto *const state = session_support::ScopedCompletionSlotGate<
                            HipReadbackGatePolicy>::active_context()
                            .load(std::memory_order_acquire);
    if (state == nullptr ||
        kind != backend_detail::StreamWaitKind::prediction_readback) {
      direct(stream);
      return;
    }
    state->on_matching_wait(
        [&] { direct(stream); },
        [] {
          throw kamerton::dtypes::NonFiniteError(
              "simulated nonfinite prediction readback on HIP device");
        });
  }
};

using ScopedHipReadbackGate =
    session_support::ScopedCompletionSlotGate<HipReadbackGatePolicy>;

/** Adapts shipping ResidentTrainOwner::predict (which invokes shipping
 * HipDeviceExecutor::graph_output_resident -> complete_prediction ->
 * HipPredictionReadbackPort::synchronize()) to PreparedForwardSequenceImpl. */
class ResidentTrainPredictionAdapter final
    : public runner::detail::ForwardStepPredictor {
public:
  ResidentTrainPredictionAdapter(
      const kamerton::configuration::AdmittedConfiguration &train_cfg,
      std::span<const kamerton::artifacts::ArtifactPayload> train_inputs)
      : train_cfg_(train_cfg), owner_(runner::detail::load_training_parameters(
                                   train_cfg_, train_inputs)),
        source_state_(runner::detail::admit_producer_training_state(
            train_cfg_, owner_, train_inputs)),
        resident_(train_cfg_, owner_, source_state_.optimizer_state(),
                  kamerton::hip::optimizer::OptimizerFreezeSelection({})) {}

  [[nodiscard]] engine::GraphOutput
  predict(const kamerton::dtypes::TensorView<float> &input) override {
    return resident_.predict(input);
  }

  [[nodiscard]] std::uint64_t
  completed_forward_count() const noexcept override {
    return resident_.completed_forward_count();
  }

private:
  kamerton::configuration::AdmittedConfiguration train_cfg_;
  engine::InitializedEngine owner_;
  kamerton::hip::optimizer::OptimizerStateAndLedger source_state_;
  runner::detail::ResidentTrainOwner resident_;
};

[[nodiscard]] session_support::GatedSessionArtifactSnapshot
run_hip_device_forward_session(
    bool via_graph_output_resident,
    const session_support::GatedSessionMode &mode,
    const session_support::GatedSessionControlOptions &options) {
  session_support::SourceBindingFixture binding(
      via_graph_output_resident ? "kamerton-hip-device-resident-predict"
                                : "kamerton-hip-device-forward-seq");
  std::string request_text;
  std::vector<kamerton::artifacts::ArtifactPayload> admitted_inputs;
  std::optional<kamerton::configuration::AdmittedConfiguration> train_cfg;
  std::vector<kamerton::artifacts::ArtifactPayload> train_inputs;
  if (!via_graph_output_resident) {
    auto fwd = build_hip_forward_session_request(mode.limit);
    admitted_inputs = std::move(fwd.inputs);
    request_text = std::move(fwd.request_json);
  } else {
    const training::TrainingCase row{.bf16 = true,
                                     .loss = "mean_squared_error",
                                     .optimizer = "adamw32",
                                     .width = 16U};
    const auto train_fix = train_support::train_fixture(row, 2U);
    train_inputs = train_support::request_inputs(train_fix);
    const auto train_req = protocol::parse_request(session_support::bytes_of(
        train_support::train_request(train_fix, true, train_inputs)));
    train_cfg.emplace(runner::detail::admit_configuration(train_req));

    std::string fwd_cfg = train_fix.configuration;
    const auto opt_pos = fwd_cfg.find("\"optimizer_configuration\":");
    const auto wk_pos = fwd_cfg.find(",\"workload_configuration\":");
    REQUIRE(opt_pos != std::string::npos);
    REQUIRE(wk_pos != std::string::npos);
    fwd_cfg = fwd_cfg.substr(0U, opt_pos) + "\"optimizer_configuration\":null" +
              ",\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":"
              "null}}";
    admitted_inputs.push_back(train_inputs.front());
    admitted_inputs.push_back(forward_helpers::control_input(mode.limit));
    admitted_inputs.push_back(runner::process_test_support::tensor_input(
        "step_00000000_input", train_support::step_input_pack(row, 0U)));
    admitted_inputs.push_back(runner::process_test_support::tensor_input(
        "step_00000001_input", train_support::step_input_pack(row, 1U)));
    request_text = runner::test_support::populated_request_json(
        "forward", fwd_cfg, training::execution(true), admitted_inputs,
        forward_helpers::output_declaration("output"));
  }
  for (const auto &item : admitted_inputs) {
    runner::process_test_support::write_fixture(
        binding.root() / item.reference().path(), item.bytes());
  }
  const std::array<std::string, 1U> output_paths{"outputs/output"};
  return session_support::run_gated_session_snapshot(
      binding, request_text, mode, options, output_paths,
      [&](session_support::ChildCompletionGate gate) {
        std::optional<ScopedHipReadbackGate> readback_gate;
        if (gate.active()) {
          readback_gate.emplace(gate, mode.run_count, options.detach_wait);
        }
        std::optional<kamerton::configuration::AdmittedConfiguration> cfg;
        std::optional<engine::InitializedEngine> weights;
        session::SessionPreparedWork<runner::detail::PreparedForwardSequence,
                                     runner::detail::PreparedTrain>
            work;
        return run_hip_guarded_session(
            "forward", binding, work,
            [&](const protocol::RunnerRequest &request,
                kamerton::runner::TrainSchedule) {
              cfg.emplace(runner::detail::admit_configuration(request));
              if (!via_graph_output_resident) {
                weights.emplace(runner::detail::load_graph_parameters(
                    request, *cfg, admitted_inputs));
                work.forward = runner::detail::prepare_forward_sequence(
                    request, *cfg, admitted_inputs, *weights,
                    protocol::ForwardSequenceMode::session_maximum);
                return;
              }
              work.forward =
                  runner::detail::prepare_forward_sequence_with_predictor(
                      request, *cfg, admitted_inputs,
                      std::make_unique<ResidentTrainPredictionAdapter>(
                          *train_cfg, train_inputs),
                      protocol::ForwardSequenceMode::session_maximum);
            });
      });
}

} // namespace

TEST_CASE("Should withhold HIP device session RUN ACK until shipping "
          "prediction stream synchronization completes when real GPU adapters "
          "execute") {
  // Given: both shipping HIP prediction readback paths on real GPU hardware
  // (DeviceResidentInferenceOwner::predict -> publish_output_only and
  // ResidentTrainOwner::predict -> HipDeviceExecutor::graph_output_resident ->
  // HipPredictionReadbackPort::synchronize) gated beneath
  // DeviceContext::synchronize().
  const session_support::GatedSessionMode mode{
      "hip_device_forward", "forward", false, 3U, 2U, "non_finite"};
  for (const bool via_graph_output_resident : {false, true}) {
    CAPTURE(via_graph_output_resident);
    // When: each shipping HIP adapter runs gated, unheld, failed-while-held,
    // and with a detached completion wait over real OS pipes.
    // Then: RUN ACK waits for real stream synchronization with byte-identical
    // GPU outputs, detached waits fail with premature ACK, and failures emit
    // no ACK.
    session_support::verify_gated_session_control_matrix(
        mode.run_count, mode.failure_reason,
        [&](const session_support::GatedSessionControlOptions &options) {
          return run_hip_device_forward_session(via_graph_output_resident, mode,
                                                options);
        });
  }
}
