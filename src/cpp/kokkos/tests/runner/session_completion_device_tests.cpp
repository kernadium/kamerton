#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../source/backend/device_storage/device_tensor_internal.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "session_completion_test_support.hpp"

namespace {
namespace backend = kamerton::kokkos::backend;
namespace backend_detail = backend::detail;
namespace optimizer = kamerton::kokkos::optimizer;
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace runner = kamerton::kokkos::runner;
namespace kokkos_completion = runner::session_completion_support;
namespace protocol = kamerton::contracts::protocol;
namespace session = kamerton::runner::ordinary_session;
namespace session_support = kamerton::test::ordinary_session_support;

struct KokkosFenceGateContext final {
  KokkosFenceGateContext(std::string_view label, bool is_train,
                         session_support::ChildCompletionGate gate,
                         std::uint64_t target_hit, bool detach_wait)
      : state(gate, target_hit, detach_wait), expected_label(label),
        train_mode(is_train) {}

  session_support::GatedHookState state;
  std::string_view expected_label;
  bool train_mode = false;
};

struct KokkosFenceGatePolicy final {
  using Context = KokkosFenceGateContext;

  [[nodiscard]] static std::atomic<backend_detail::ExecutionSpaceFenceWait> &
  slot() noexcept {
    return backend_detail::execution_space_fence_wait_slot();
  }

  static void wait(const backend::DeviceExecutionSpace &space,
                   const char *label,
                   backend_detail::DirectExecutionSpaceFence direct_fence) {
    auto *const self = session_support::ScopedCompletionSlotGate<
                           KokkosFenceGatePolicy>::active_context()
                           .load(std::memory_order_acquire);
    if (self == nullptr || label == nullptr ||
        std::string_view(label) != self->expected_label) {
      direct_fence(space, label);
      return;
    }
    const bool is_train = self->train_mode;
    self->state.on_matching_wait(
        [&] { direct_fence(space, label); },
        [is_train] {
          if (is_train) {
            throw optimizer::OptimizerError(
                optimizer::OptimizerErrorCode::nonfinite_value,
                "simulated nonfinite AdamW32 completion on Kokkos device");
          }
          throw backend::DeviceError(
              backend::DeviceErrorCode::non_finite,
              "simulated nonfinite forward completion on Kokkos device");
        });
  }
};

using ScopedKokkosFenceGate =
    session_support::ScopedCompletionSlotGate<KokkosFenceGatePolicy>;

struct AuthenticKokkosSessionFixtures final {
  fixture::ProcessResult train_init;
  fixture::ProcessResult forward_init;
};

[[nodiscard]] AuthenticKokkosSessionFixtures make_authentic_init_fixtures() {
  const auto train_cfg = fixture::current_configuration(
      fixture::configuration::NumericDataType::fp32,
      fixture::configuration::OptimizerVariant::adamw32, false);
  constexpr std::array<std::string_view, 5U> train_outputs{
      "initial_parameters", "initialization_record", "initial_optimizer_state",
      "initial_optimizer_state_tensorpack", "initial_neuron_reset_ledger"};
  auto train_init = fixture::run(
      "init", train_cfg,
      {fixture::control("initialization_input",
                        R"({"parameter_seed":"0x0000000000000123"})")},
      train_outputs);

  auto fwd_init_cfg = fixture::current_configuration(
      fixture::configuration::NumericDataType::fp32,
      fixture::configuration::OptimizerVariant::adamw32, false);
  fixture::replace(fwd_init_cfg, "optimizer_configuration",
                   {.storage = nullptr});
  constexpr std::array<std::string_view, 2U> fwd_outputs{
      "initial_parameters", "initialization_record"};
  auto forward_init = fixture::run(
      "init", fwd_init_cfg,
      {fixture::control("initialization_input",
                        R"({"parameter_seed":"0x0000000000000123"})")},
      fwd_outputs);
  return {
      .train_init = std::move(train_init),
      .forward_init = std::move(forward_init),
  };
}

[[nodiscard]] session_support::GatedSessionArtifactSnapshot
run_kokkos_device_session(
    const AuthenticKokkosSessionFixtures &init_fixtures,
    const session_support::GatedSessionMode &mode,
    std::string_view target_fence_label,
    const session_support::GatedSessionControlOptions &options) {
  session_support::SourceBindingFixture binding(
      "kamerton-kokkos-device-session-gate");
  std::vector<kamerton::artifacts::ArtifactPayload> inputs;
  std::vector<std::string_view> output_names;
  if (mode.verb == "train") {
    inputs = fixture::initial_state(init_fixtures.train_init);
    inputs.push_back(fixture::control("freeze_selection",
                                      R"({"frozen_cohort_ordinals":[]})"));
    inputs.push_back(fixture::scalar("step_00000000_input", 0.25F));
    inputs.push_back(fixture::scalar("step_00000000_target", 0.5F));
    inputs.push_back(fixture::scalar("step_00000001_input", 0.75F));
    inputs.push_back(fixture::scalar("step_00000001_target", -0.25F));
    if (mode.cyclic) {
      inputs.push_back(fixture::control(
          std::string(protocol::train_sequence_control_role),
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
              std::to_string(mode.limit) + "}"));
    }
    output_names = {"next_parameters", "next_optimizer_state",
                    "next_optimizer_state_tensorpack",
                    "next_neuron_reset_ledger"};
  } else {
    inputs = {
        fixture::renamed(
            fixture::output(init_fixtures.forward_init, "initial_parameters"),
            "parameters"),
        fixture::control(
            std::string(protocol::forward_sequence_control_role),
            R"({"forward_count":)" + std::to_string(mode.limit) +
                R"(,"schema":"kamerton.forward-sequence-control/v1"})"),
        fixture::scalar("step_00000000_input", 0.25F),
        fixture::scalar("step_00000001_input", -0.5F),
    };
    output_names = {"output"};
  }
  const auto prepared = kokkos_completion::materialize_kokkos_session_request(
      binding.root(), "kokkos_device_completion_control", mode.verb, inputs,
      output_names);
  return session_support::run_gated_session_snapshot(
      binding, prepared.request_json, mode, options, prepared.output_paths,
      [&](session_support::ChildCompletionGate gate) {
        std::unique_ptr<Kokkos::ScopeGuard> runtime =
            std::make_unique<Kokkos::ScopeGuard>();
        std::optional<ScopedKokkosFenceGate> fence_gate;
        if (gate.active()) {
          fence_gate.emplace(target_fence_label, mode.verb == "train", gate,
                             mode.run_count, options.detach_wait);
        }
        return kokkos_completion::run_kokkos_guarded_session(
            mode.verb, binding,
            [&](const protocol::RunnerRequest &request,
                const kamerton::kokkos::configuration::AdmittedConfiguration
                    &cfg) {
              return runner::detail::prepare_forward_sequence(
                  request, cfg, prepared.inputs,
                  protocol::ForwardSequenceMode::session_maximum);
            },
            [&](const protocol::RunnerRequest &request,
                const kamerton::kokkos::configuration::AdmittedConfiguration
                    &cfg,
                kamerton::runner::TrainSchedule schedule) {
              return runner::detail::prepare_train(request, cfg,
                                                   prepared.inputs, schedule);
            });
      });
}

} // namespace

TEST_CASE("Should withhold Kokkos device session RUN ACK until shipping "
          "kernel or optimizer fence completes when real GPU adapters "
          "execute") {
  // Given: authentic on-disk initial states from the shipping Kokkos init
  // executable (leaving the parent process free of Kokkos/ROCm threads before
  // fork) and shipping prepare_forward_sequence / prepare_train gated beneath
  // read_completed_kernel_status() and execute_adamw32_program().
  REQUIRE_FALSE(Kokkos::is_initialized());
  const auto init_fixtures = make_authentic_init_fixtures();
  REQUIRE_FALSE(Kokkos::is_initialized());
  struct DeviceMode final {
    session_support::GatedSessionMode session;
    std::string_view fence_label;
  };
  const std::array cases{
      DeviceMode{
          {"forward_prefix", "forward", false, 3U, 2U, "non_finite"},
          "Kamerton ordinary dense-forward completion",
      },
      DeviceMode{
          {"fixed_train", "train", false, 2U, 2U, "nonfinite_value"},
          "Kamerton AdamW32 program completion",
      },
      DeviceMode{
          {"cyclic_train_prefix", "train", true, 5U, 2U, "nonfinite_value"},
          "Kamerton AdamW32 program completion",
      },
  };
  for (const auto &entry : cases) {
    CAPTURE(entry.session.label);
    // When: each shipping Kokkos device session runs gated, unheld,
    // failed-while-held, and with a detached completion wait over real OS
    // pipes.
    // Then: RUN ACK waits for real fence completion with byte-identical GPU
    // outputs, detached waits fail with premature ACK, and failures emit no
    // ACK.
    session_support::verify_gated_session_control_matrix(
        entry.session.run_count, entry.session.failure_reason,
        [&](const session_support::GatedSessionControlOptions &options) {
          return run_kokkos_device_session(init_fixtures, entry.session,
                                           entry.fence_label, options);
        });
  }
  CHECK_FALSE(Kokkos::is_initialized());
}
