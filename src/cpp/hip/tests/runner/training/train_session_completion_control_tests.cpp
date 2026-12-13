#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../../test/runner/shared_ordinary_session_gated_owners.hpp"
#include "../../../source/backend/nonfinite_device_status/nonfinite_device_status.hpp"
#include "../../../source/backend/nonfinite_device_status/prediction_readback_completion.hpp"
#include "../../../source/optimizer/device/device_step.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/forward_sequence.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "../forward/forward_sequence_test_helpers.hpp"
#include "hip_session_completion_support.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "receipt_port_test_support.hpp"
#include "train_step_test_support.hpp"
#include "train_test_support.hpp"

namespace {
using namespace kamerton::hip::runner::session_completion_support;
namespace backend_detail = kamerton::hip::backend::detail;
namespace optimizer = kamerton::hip::optimizer;
namespace port = optimizer::device_port;
namespace engine = kamerton::hip::engine;
namespace support = optimizer::optimizer_state_test_support;
namespace training = runner::train_step_test_support;
namespace train_support = runner::train_test_support;
using runner::receipt_port_test_support::ReceiptPort;

/** Exercises HIP's real apply_step_on_device -> StatusBatchScope::finish() ->
 * OptimizerDevicePort::finish_status_batch() synchronization boundary inside a
 * live ordinary_session::run_session_process loop without calling GPU kernels.
 */
class HipGatedTrain final : public runner::detail::PreparedTrain {
public:
  HipGatedTrain(const protocol::RunnerRequest &request,
                const kamerton::configuration::AdmittedConfiguration &config,
                std::span<const kamerton::artifacts::ArtifactPayload> inputs,
                kamerton::runner::TrainSchedule schedule,
                session_support::ChildCompletionGate gate, bool detach_wait)
      : request_(request), config_(config), inputs_(inputs),
        owner_(runner::detail::load_training_parameters(config_, inputs)),
        source_generation_(
            owner_.parameter_registry().generation_identity().value()),
        source_state_(runner::detail::admit_producer_training_state(
            config_, owner_, inputs)),
        expected_(support::make_aged_host_candidate(
            config_, support::step_content(), owner_.parameter_registry(),
            source_state_.optimizer_state(), 0.125F, true)),
        cursor_(kamerton::runner::TrainSessionCursor::for_schedule(
            schedule,
            {
                .fixed_step_count = 1U,
                .initial_update_count = source_state_.optimizer_state()
                                            .cohort_ages()
                                            .update_count(),
            })),
        gate_(gate), detach_wait_(detach_wait) {
    device_state_.emplace(optimizer::admit_state_on_device(
        config_, owner_.parameter_registry(), source_state_.optimizer_state(),
        port_));
    frozen_.emplace(optimizer::admit_freeze_selection_on_device(
        config_.model_configuration(), optimizer::OptimizerFreezeSelection({}),
        port_));
    for (const auto &entry : owner_.parameter_registry().entries()) {
      views_.parameters.push_back(port_.view(entry.tensor().values()));
      views_.gradients.push_back(port_.view(entry.tensor().values()));
    }
    port_.prepare_step(expected_.parameter_registry(),
                       expected_.optimizer_state());
    port_.on_finish_status_batch = [this]() -> std::uint32_t {
      auto handle = std::make_unique<
          session_support::DeferredCompletionHandle<std::uint32_t>>(
          gate_, [](char token) -> std::uint32_t {
            return token == 'R' ? 0U : port::result_nonfinite_status;
          });
      if (detach_wait_) {
        detached_.push_back(std::move(handle));
        return 0U;
      }
      return handle->wait_until_complete();
    };
  }

protected:
  [[nodiscard]] kamerton::runner::TrainSessionCursor &
  cursor() noexcept override {
    return cursor_;
  }
  [[nodiscard]] const kamerton::runner::TrainSessionCursor &
  cursor() const noexcept override {
    return cursor_;
  }

  void run_fixed_steps(kamerton::runner::FixedStepRange range) override {
    REQUIRE(range.count == 1U);
    candidate_.emplace(optimizer::apply_step_on_device(
        config_, views_, *device_state_, *frozen_, port_));
  }

  void run_cyclic_steps(std::uint32_t count) override {
    REQUIRE(count == 1U);
    const auto pair = cursor_.next_pair_index();
    candidate_.emplace(optimizer::apply_step_on_device(
        config_, views_, *device_state_, *frozen_, port_));
    cursor_.record_completed_step({
        .pair_index = pair,
        .incoming_generation = source_generation_,
        .outgoing_generation =
            expected_.parameter_registry().generation_identity().value(),
    });
  }

  [[nodiscard]] FinishedTrainResult finish_and_publish() override {
    auto published_candidate = optimizer::publish_device_sequence(
        config_, owner_.parameter_registry(), source_state_.optimizer_state(),
        *candidate_, expected_.parameter_registry().generation_identity(), 1U,
        port_);
    auto [params_candidate, opt_candidate] =
        std::move(published_candidate).release();
    engine::adopt_parameters(owner_, std::move(params_candidate));
    const auto final_count = opt_candidate.cohort_ages().update_count();
    auto artifacts = runner::detail::publish_next_state(
        request_, config_, owner_.parameter_registry(), source_state_,
        opt_candidate);
    protocol::detail::JsonValue::Array records;
    records.push_back(kamerton::runner::make_train_step_record({
        .step_ordinal = "00000000",
        .input = runner::detail::training_input(inputs_, "step_00000000_input")
                     .reference(),
        .target =
            runner::detail::training_input(inputs_, "step_00000000_target")
                .reference(),
        .loss = 0.25F,
        .incoming_generation = source_generation_,
        .outgoing_generation =
            expected_.parameter_registry().generation_identity().value(),
    }));
    return {
        .result =
            {
                .outputs = std::move(artifacts.outputs),
                .update_evidence = std::move(artifacts.update_evidence),
                .source_configuration_sha256 =
                    std::move(artifacts.source_configuration_sha256),
                .train_steps = std::move(records),
            },
        .final_update_count = final_count,
    };
  }

private:
  const protocol::RunnerRequest &request_;
  const kamerton::configuration::AdmittedConfiguration &config_;
  std::span<const kamerton::artifacts::ArtifactPayload> inputs_;
  engine::InitializedEngine owner_;
  std::string source_generation_;
  optimizer::OptimizerStateAndLedger source_state_;
  optimizer::OptimizerStepCandidate expected_;
  kamerton::runner::TrainSessionCursor cursor_;
  session_support::ChildCompletionGate gate_;
  bool detach_wait_ = false;
  ReceiptPort port_;
  optimizer::DeviceParameterGradientViews views_;
  std::optional<optimizer::DeviceOptimizerState> device_state_;
  std::optional<port::DeviceView> frozen_;
  std::optional<optimizer::DeviceOptimizerStepCandidate> candidate_;
  std::vector<
      std::unique_ptr<session_support::DeferredCompletionHandle<std::uint32_t>>>
      detached_;
};

struct ReadbackResult final {
  std::vector<float> output;
  std::uint32_t output_status = 0U;
};

/** Exercises shipping PreparedForwardSequenceImpl and shipping
 * complete_prediction_readback() synchronization without calling GPU kernels.
 */
class GatedHipPredictionPredictor final
    : public runner::detail::ForwardStepPredictor {
public:
  GatedHipPredictionPredictor(std::uint64_t gate_on_count,
                              session_support::ChildCompletionGate gate,
                              bool detach_wait)
      : gate_on_count_(gate_on_count), gate_(gate), detach_wait_(detach_wait) {}

  [[nodiscard]] engine::GraphOutput
  predict(const kamerton::dtypes::TensorView<float> &input) override {
    const float lead = input.value_at(std::array<std::uint64_t, 2U>{0U, 0U});
    const float next = input.value_at(std::array<std::uint64_t, 2U>{0U, 1U});
    const std::vector<float> computed{
        lead + (0.25F * static_cast<float>(completed_ + 1U)),
        next - 0.125F,
    };
    const bool gated_step = (completed_ + 1U) == gate_on_count_;
    struct GatedReadbackPort final {
      const std::vector<float> *computed_values;
      session_support::ChildCompletionGate gate;
      bool gated = false;
      bool detach = false;
      std::vector<std::unique_ptr<
          session_support::DeferredCompletionHandle<ReadbackResult>>>
          *detached = nullptr;
      backend_detail::PredictionReadbackBuffers buffers{};
      std::unique_ptr<session_support::DeferredCompletionHandle<ReadbackResult>>
          pending;

      void enqueue_download(
          const backend_detail::PredictionReadbackBuffers &target) {
        buffers = target;
        if (!gated) {
          return;
        }
        const std::vector<float> values = *computed_values;
        pending = std::make_unique<
            session_support::DeferredCompletionHandle<ReadbackResult>>(
            gate, [values](char token) -> ReadbackResult {
              if (token != 'R') {
                return {
                    .output = values,
                    .output_status = backend_detail::status_mask(
                        backend_detail::NonFiniteDeviceStatusBit::
                            forward_projection_nonfinite),
                };
              }
              return {.output = values, .output_status = 0U};
            });
      }

      void synchronize() {
        if (!gated) {
          std::ranges::copy(*computed_values, buffers.output.begin());
          return;
        }
        if (detach) {
          detached->push_back(std::move(pending));
          return;
        }
        const ReadbackResult completed = pending->wait_until_complete();
        std::ranges::copy(completed.output, buffers.output.begin());
        buffers.output_status.front() = completed.output_status;
      }
    };

    const kamerton::configuration::TensorShape output_shape(
        std::array<std::uint64_t, 2U>{1U, 2U});
    auto tensor = backend_detail::complete_prediction_readback(
        output_shape, 1U,
        GatedReadbackPort{
            .computed_values = &computed,
            .gate = gate_,
            .gated = gated_step,
            .detach = detach_wait_,
            .detached = &detached_,
            .buffers = {},
            .pending = nullptr,
        });
    ++completed_;
    return tensor;
  }

  [[nodiscard]] std::uint64_t
  completed_forward_count() const noexcept override {
    return completed_;
  }

private:
  std::uint64_t gate_on_count_ = 1U;
  std::uint64_t completed_ = 0U;
  session_support::ChildCompletionGate gate_;
  bool detach_wait_ = false;
  std::vector<std::unique_ptr<
      session_support::DeferredCompletionHandle<ReadbackResult>>>
      detached_;
};

[[nodiscard]] session_support::GatedSessionArtifactSnapshot
run_hip_gated_session(
    const session_support::GatedSessionMode &mode,
    const session_support::GatedSessionControlOptions &options) {
  session_support::SourceBindingFixture binding("kamerton-hip-session-gate");
  std::string request_text;
  std::vector<kamerton::artifacts::ArtifactPayload> admitted_inputs;
  std::vector<std::string> output_paths;
  if (mode.verb == "train") {
    const training::TrainingCase row{.bf16 = false,
                                     .loss = "mean_squared_error",
                                     .optimizer = "adamw32",
                                     .width = 16U};
    const auto fixture =
        train_support::train_fixture(row, mode.cyclic ? 2U : 1U);
    admitted_inputs = train_support::request_inputs(fixture);
    if (mode.cyclic) {
      const std::string ctrl =
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
          std::to_string(mode.limit) + "}";
      const auto raw = session_support::bytes_of(ctrl);
      admitted_inputs.push_back(runner::process_test_support::json_input(
          "train_sequence_control", "kamerton:engine_protocol:1.0",
          std::vector<std::byte>(raw.begin(), raw.end())));
    }
    request_text =
        train_support::train_request(fixture, false, admitted_inputs);
    output_paths = {"outputs/next_parameters", "outputs/next_optimizer_state",
                    "outputs/next_optimizer_state_tensorpack",
                    "outputs/next_neuron_reset_ledger"};
  } else {
    auto fwd = build_hip_forward_session_request(mode.limit);
    admitted_inputs = std::move(fwd.inputs);
    request_text = std::move(fwd.request_json);
    output_paths = {"outputs/output"};
  }
  for (const auto &item : admitted_inputs) {
    runner::process_test_support::write_fixture(
        binding.root() / item.reference().path(), item.bytes());
  }
  return session_support::run_gated_session_snapshot(
      binding, request_text, mode, options, output_paths,
      [&](session_support::ChildCompletionGate gate) {
        std::optional<kamerton::configuration::AdmittedConfiguration> cfg;
        session::SessionPreparedWork<runner::detail::PreparedForwardSequence,
                                     runner::detail::PreparedTrain>
            work;
        return run_hip_guarded_session(
            mode.verb, binding, work,
            [&](const protocol::RunnerRequest &request,
                kamerton::runner::TrainSchedule schedule) {
              cfg.emplace(runner::detail::admit_configuration(request));
              if (request.verb() == "forward") {
                work.forward =
                    runner::detail::prepare_forward_sequence_with_predictor(
                        request, *cfg, admitted_inputs,
                        std::make_unique<GatedHipPredictionPredictor>(
                            mode.run_count, gate, options.detach_wait),
                        protocol::ForwardSequenceMode::session_maximum);
                return;
              }
              work.train = std::make_unique<HipGatedTrain>(
                  request, *cfg, admitted_inputs, schedule, gate,
                  options.detach_wait);
            });
      });
}

} // namespace

TEST_CASE("Should withhold HIP session RUN ACK and detect detached waits when "
          "optimizer or forward completion is held") {
  // Given: HIP fixed-horizon train, cyclic train (via apply_step_on_device ->
  // finish_status_batch), and forward prefix (via PreparedForwardSequenceImpl
  // -> complete_prediction_readback) sessions over real OS pipes.
  const std::array modes{
      session_support::GatedSessionMode{"fixed_train", "train", false, 1U, 1U,
                                        "optimizer_failure"},
      session_support::GatedSessionMode{"cyclic_train", "train", true, 3U, 1U,
                                        "optimizer_failure"},
      session_support::GatedSessionMode{"forward_prefix", "forward", false, 3U,
                                        2U, "non_finite"},
  };
  for (const auto &mode : modes) {
    CAPTURE(mode.verb);
    CAPTURE(mode.cyclic);
    // When: each HIP session runs gated, unheld, failed-while-held, and with a
    // detached completion wait mutation.
    // Then: RUN ACK waits for release with byte-for-byte artifact parity,
    // detached waits fail with premature ACK, and failures emit no ACK.
    session_support::verify_gated_session_control_matrix(
        mode.run_count, mode.failure_reason,
        [&](const session_support::GatedSessionControlOptions &options) {
          return run_hip_gated_session(mode, options);
        });
  }
}

TEST_CASE("Should map non-finite prediction output in "
          "complete_prediction_readback to exit code 3 when guarded by the "
          "HIP runner") {
  // Given: clean device status words paired with a NaN or +Inf output element
  // downloaded through shipping complete_prediction_readback().
  const auto fwd = build_hip_forward_session_request(1U);
  const auto request =
      protocol::parse_request(session_support::bytes_of(fwd.request_json));
  const kamerton::configuration::TensorShape output_shape(
      std::array<std::uint64_t, 2U>{1U, 2U});
  for (const float bad_value : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity()}) {
    CAPTURE(bad_value);
    struct NonFiniteOutputPort final {
      float bad = 0.0F;
      backend_detail::PredictionReadbackBuffers buffers;
      void enqueue_download(
          const backend_detail::PredictionReadbackBuffers &target) {
        buffers = target;
      }
      void synchronize() {
        buffers.output[0U] = 0.5F;
        buffers.output[1U] = bad;
      }
    };
    // When: complete_prediction_readback executes directly and inside
    // runner::guard_request_operation().
    CHECK_THROWS_AS(
        static_cast<void>(backend_detail::complete_prediction_readback(
            output_shape, 1U,
            NonFiniteOutputPort{.bad = bad_value, .buffers = {}})),
        kamerton::dtypes::NonFiniteError);
    const auto failure = runner::guard_request_operation(request, [&] {
      static_cast<void>(backend_detail::complete_prediction_readback(
          output_shape, 1U,
          NonFiniteOutputPort{.bad = bad_value, .buffers = {}}));
    });
    // Then: the HIP runner classifies the non-finite prediction output as
    // exit code 3 with reason_code non_finite.
    REQUIRE(failure.has_value());
    CHECK(failure->exit_code() == 3U);
    CHECK(session_support::bytes_to_string(failure->report_bytes())
              .contains("\"reason_code\":\"non_finite\""));
  }
}
