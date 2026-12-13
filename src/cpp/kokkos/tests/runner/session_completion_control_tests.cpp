#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../source/backend/device_storage/device_tensor_internal.hpp"
#include "../../source/backend/optimizer_device/optimizer_device_internal.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "session_completion_test_support.hpp"

namespace {
namespace backend_detail = kamerton::kokkos::backend::detail;
namespace optimizer_detail = kamerton::kokkos::optimizer::detail;
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace runner = kamerton::kokkos::runner;
namespace kokkos_completion = runner::session_completion_support;
namespace protocol = kamerton::contracts::protocol;
namespace session = kamerton::runner::ordinary_session;
namespace session_support = kamerton::test::ordinary_session_support;

/** Controllable Kokkos execution-space fence passed directly into shipping
 * complete_checked_kernel_status() (forward) and complete_adamw32_program()
 * (train) without initializing the Kokkos HIP runtime. In-flight work is
 * launched before the completion call so deleting or detaching
 * execution_space.fence() emits a premature RUN ACK immediately. */
class GatedKokkosExecutionSpace final {
public:
  using Handle = session_support::DeferredCompletionHandle<std::uint32_t>;

  GatedKokkosExecutionSpace(session_support::ChildCompletionGate gate,
                            std::string_view expected_label,
                            std::uint32_t failure_status_bits, bool active,
                            bool detach_wait,
                            std::vector<std::unique_ptr<Handle>> &detached)
      : expected_label_(expected_label), detach_wait_(detach_wait),
        detached_(&detached) {
    if (active) {
      pending_ = std::make_unique<Handle>(
          gate, [failure_status_bits](char token) -> std::uint32_t {
            return token == 'R' ? 0U : failure_status_bits;
          });
    }
  }

  ~GatedKokkosExecutionSpace() {
    if (pending_) {
      detached_->push_back(std::move(pending_));
    }
  }

  GatedKokkosExecutionSpace(const GatedKokkosExecutionSpace &) = delete;
  GatedKokkosExecutionSpace &
  operator=(const GatedKokkosExecutionSpace &) = delete;
  GatedKokkosExecutionSpace(GatedKokkosExecutionSpace &&) = delete;
  GatedKokkosExecutionSpace &operator=(GatedKokkosExecutionSpace &&) = delete;

  void fence(const char *label) const {
    if (label == nullptr || std::string_view(label) != expected_label_) {
      throw std::logic_error("unexpected Kokkos completion fence label");
    }
    if (!pending_) {
      status_word_ = 0U;
      return;
    }
    if (detach_wait_) {
      detached_->push_back(std::move(pending_));
      status_word_ = 0U;
      return;
    }
    auto handle = std::move(pending_);
    status_word_ = handle->wait_until_complete();
  }

  [[nodiscard]] std::uint32_t status_word() const noexcept {
    return status_word_;
  }

private:
  std::string_view expected_label_;
  bool detach_wait_ = false;
  mutable std::uint32_t status_word_ = 0U;
  mutable std::unique_ptr<Handle> pending_;
  std::vector<std::unique_ptr<Handle>> *detached_ = nullptr;
};

/** Shipping PreparedForwardSequenceImpl backend exercising shipping
 * complete_checked_kernel_status() -> execution_space.fence() ->
 * require_clean_status(). */
class GatedKokkosForwardBackend final
    : public runner::detail::ForwardSequenceBackend {
public:
  GatedKokkosForwardBackend(std::uint64_t gate_on_count,
                            session_support::ChildCompletionGate gate,
                            bool detach_wait)
      : gate_on_count_(gate_on_count), gate_(gate), detach_wait_(detach_wait) {}

  [[nodiscard]] std::uint64_t run_step(std::uint64_t step_index) override {
    constexpr const char *fence_label = "Kamerton dense forward completion";
    const GatedKokkosExecutionSpace space(
        gate_, fence_label,
        static_cast<std::uint32_t>(
            backend_detail::DeviceStatusBit::arithmetic_nonfinite),
        (step_index + 1U) == gate_on_count_, detach_wait_, detached_);
    const backend_detail::KernelCompletionLabels labels{
        .launch_error_context = "dense forward launch",
        .completion_fence_label = fence_label,
    };
    const std::uint32_t status = backend_detail::complete_checked_kernel_status(
        space, labels, [](std::string_view) {},
        [&]() -> std::uint32_t { return space.status_word(); });
    backend_detail::require_clean_status(status, "dense forward");
    const auto payload =
        fixture::scalar("output", 0.25F * static_cast<float>(step_index + 1U));
    last_output_bytes_.assign(payload.bytes().begin(), payload.bytes().end());
    ++completed_;
    return completed_;
  }

  [[nodiscard]] std::vector<std::byte> encode_final_output() const override {
    return last_output_bytes_;
  }

private:
  std::uint64_t gate_on_count_ = 1U;
  std::uint64_t completed_ = 0U;
  session_support::ChildCompletionGate gate_;
  bool detach_wait_ = false;
  std::vector<std::byte> last_output_bytes_;
  std::vector<
      std::unique_ptr<session_support::DeferredCompletionHandle<std::uint32_t>>>
      detached_;
};

/** Shipping KokkosPreparedTrain backend exercising shipping
 * complete_adamw32_program() -> execution_space.fence() ->
 * require_clean_status_word() -> require_completion_control(). */
class GatedKokkosTrainBackend final
    : public runner::detail::PreparedTrainBackend {
public:
  GatedKokkosTrainBackend(const protocol::RunnerRequest &request,
                          std::uint64_t gate_on_count,
                          session_support::ChildCompletionGate gate,
                          bool detach_wait)
      : request_(request), gate_on_count_(gate_on_count), gate_(gate),
        detach_wait_(detach_wait) {}

  [[nodiscard]] std::uint64_t initial_update_count() const noexcept override {
    return 0U;
  }

  void bind_session(std::span<const runner::detail::TrainStep> /*steps*/,
                    kamerton::runner::TrainSessionCursor &cursor) override {
    cursor_ = &cursor;
  }

  void run_fixed_steps(kamerton::runner::FixedStepRange range) override {
    for (std::uint32_t offset = 0U; offset < range.count; ++offset) {
      const auto summary = execute_step();
      fixed_summaries_.push_back(summary);
    }
  }

  void run_cyclic_steps(std::uint32_t count) override {
    cursor_->require_run_count(count);
    for (std::uint32_t index = 0U; index < count; ++index) {
      const std::size_t pair_index = cursor_->next_pair_index();
      const auto summary = execute_step();
      last_cyclic_loss_ = summary.loss;
      cursor_->record_completed_step({
          .pair_index = pair_index,
          .incoming_generation = summary.incoming_generation,
          .outgoing_generation = summary.outgoing_generation,
      });
    }
  }

  [[nodiscard]] std::vector<runner::detail::CompletedTrainStepSummary>
  finish_fixed_steps() override {
    return fixed_summaries_;
  }

  [[nodiscard]] float finish_cyclic_loss() override {
    return last_cyclic_loss_;
  }

  [[nodiscard]] runner::detail::PublishedTrainOutputs build_published_outputs(
      protocol::detail::JsonValue::Array train_steps) override {
    std::vector<kamerton::artifacts::ArtifactPayload> outputs;
    outputs.reserve(request_.expected_outputs().size());
    for (const auto &decl : request_.expected_outputs()) {
      if (decl.name() == "next_parameters" ||
          decl.name() == "next_optimizer_state_tensorpack") {
        const auto pack = fixture::scalar(
            decl.name(), 0.25F * static_cast<float>(completed_steps_));
        outputs.emplace_back(decl, std::vector<std::byte>(pack.bytes().begin(),
                                                          pack.bytes().end()));
      } else {
        const auto json_bytes = protocol::detail::canonicalize_protocol_json(
            fixture::json(R"({"completed_steps":)" +
                          std::to_string(completed_steps_) + "}"));
        outputs.emplace_back(decl, json_bytes);
      }
    }
    runner::detail::ReportProvenance provenance;
    provenance.train_steps = std::move(train_steps);
    return {
        .outputs = std::move(outputs),
        .provenance = std::move(provenance),
        .final_update_count = completed_steps_,
    };
  }

private:
  [[nodiscard]] runner::detail::CompletedTrainStepSummary execute_step() {
    const GatedKokkosExecutionSpace space(
        gate_, "Kamerton AdamW32 program completion", 1U,
        (completed_steps_ + 1U) == gate_on_count_, detach_wait_, detached_);
    optimizer_detail::complete_adamw32_program(
        space, [&]() -> std::uint32_t { return space.status_word(); });
    const std::string incoming = "gen_" + std::to_string(completed_steps_);
    ++completed_steps_;
    return {
        .loss = 0.25F * static_cast<float>(completed_steps_),
        .incoming_generation = incoming,
        .outgoing_generation = "gen_" + std::to_string(completed_steps_),
    };
  }

  const protocol::RunnerRequest &request_;
  std::uint64_t gate_on_count_ = 1U;
  std::uint64_t completed_steps_ = 0U;
  session_support::ChildCompletionGate gate_;
  bool detach_wait_ = false;
  kamerton::runner::TrainSessionCursor *cursor_ = nullptr;
  std::vector<runner::detail::CompletedTrainStepSummary> fixed_summaries_;
  float last_cyclic_loss_ = 0.0F;
  std::vector<
      std::unique_ptr<session_support::DeferredCompletionHandle<std::uint32_t>>>
      detached_;
};

[[nodiscard]] kokkos_completion::PreparedKokkosSessionRequest
build_kokkos_request(const std::filesystem::path &root, std::string_view verb,
                     bool cyclic, std::uint32_t limit) {
  std::vector<kamerton::artifacts::ArtifactPayload> inputs;
  std::vector<std::string_view> output_names;
  if (verb == "train") {
    constexpr std::array<std::pair<std::string_view, float>, 6U> scalars{{
        {"parameters", 1.0F},
        {"optimizer_state_tensorpack", 0.0F},
        {"step_00000000_input", 0.25F},
        {"step_00000000_target", 0.5F},
        {"step_00000001_input", 1.25F},
        {"step_00000001_target", -0.5F},
    }};
    for (const auto &[name, value] : scalars) {
      inputs.push_back(fixture::scalar(std::string(name), value));
    }
    constexpr std::array<std::pair<std::string_view, std::string_view>, 4U>
        controls{{
            {"optimizer_state", R"({"placeholder":true})"},
            {"neuron_reset_ledger", R"({"entries":[]})"},
            {"initialization_record", R"({"placeholder":true})"},
            {"freeze_selection", R"({"frozen_cohort_ordinals":[]})"},
        }};
    for (const auto &[name, body] : controls) {
      inputs.push_back(fixture::control(std::string(name), body));
    }
    if (cyclic) {
      inputs.push_back(fixture::control(
          std::string(protocol::train_sequence_control_role),
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
              std::to_string(limit) + "}"));
    }
    output_names = {"next_parameters", "next_optimizer_state",
                    "next_optimizer_state_tensorpack",
                    "next_neuron_reset_ledger"};
  } else {
    inputs = {
        fixture::scalar("parameters", 1.0F),
        fixture::control(
            std::string(protocol::forward_sequence_control_role),
            R"({"forward_count":)" + std::to_string(limit) +
                R"(,"schema":"kamerton.forward-sequence-control/v1"})"),
        fixture::scalar("step_00000000_input", 0.25F),
        fixture::scalar("step_00000001_input", -0.5F),
    };
    output_names = {"output"};
  }
  return kokkos_completion::materialize_kokkos_session_request(
      root, "kokkos_completion_control", verb, inputs, output_names);
}

[[nodiscard]] session_support::GatedSessionArtifactSnapshot
run_kokkos_gated_case(
    const session_support::GatedSessionMode &mode,
    const session_support::GatedSessionControlOptions &options) {
  session_support::SourceBindingFixture binding("kamerton-kokkos-session-gate");
  const auto prepared =
      build_kokkos_request(binding.root(), mode.verb, mode.cyclic, mode.limit);
  return session_support::run_gated_session_snapshot(
      binding, prepared.request_json, mode, options, prepared.output_paths,
      [&](session_support::ChildCompletionGate gate) {
        const int rc = kokkos_completion::run_kokkos_guarded_session(
            mode.verb, binding,
            [&](const protocol::RunnerRequest &request,
                const kamerton::kokkos::configuration::AdmittedConfiguration
                    &cfg) {
              return runner::detail::prepare_forward_sequence_with_backend(
                  request, cfg, prepared.inputs,
                  std::make_unique<GatedKokkosForwardBackend>(
                      mode.run_count, gate, options.detach_wait),
                  protocol::ForwardSequenceMode::session_maximum);
            },
            [&](const protocol::RunnerRequest &request,
                const kamerton::kokkos::configuration::AdmittedConfiguration
                    &cfg,
                kamerton::runner::TrainSchedule schedule) {
              return runner::detail::prepare_train_with_backend(
                  request, cfg, prepared.inputs, schedule,
                  std::make_unique<GatedKokkosTrainBackend>(
                      request, mode.run_count, gate, options.detach_wait));
            });
        if (Kokkos::is_initialized() || Kokkos::is_finalized()) {
          return 97;
        }
        return rc;
      });
}

} // namespace

TEST_CASE("Should withhold Kokkos session RUN ACK and detect detached waits "
          "when completion is held") {
  // Given: an uninitialized Kokkos runtime and shipping PreparedForwardSequence
  // (complete_checked_kernel_status) and KokkosPreparedTrain
  // (complete_adamw32_program) sessions over real OS pipes.
  REQUIRE_FALSE(Kokkos::is_initialized());
  REQUIRE_FALSE(Kokkos::is_finalized());
  const std::array cases{
      session_support::GatedSessionMode{"forward_prefix", "forward", false, 3U,
                                        2U, "non_finite"},
      session_support::GatedSessionMode{"fixed_train", "train", false, 2U, 2U,
                                        "nonfinite_value"},
      session_support::GatedSessionMode{"cyclic_train_prefix", "train", true,
                                        5U, 2U, "nonfinite_value"},
  };
  for (const auto &entry : cases) {
    CAPTURE(entry.label);
    // When: each Kokkos session runs gated, unheld, failed-while-held, and
    // with a detached completion wait mutation.
    // Then: RUN ACK waits for release with exact output/report parity,
    // detached waits fail with premature ACK, and failures emit no ACK.
    session_support::verify_gated_session_control_matrix(
        entry.run_count, entry.failure_reason,
        [&](const session_support::GatedSessionControlOptions &options) {
          return run_kokkos_gated_case(entry, options);
        });
  }
  CHECK_FALSE(Kokkos::is_initialized());
  CHECK_FALSE(Kokkos::is_finalized());
}
