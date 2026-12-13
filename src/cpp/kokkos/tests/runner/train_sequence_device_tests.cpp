#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/protocol_json_test_support.hpp"
#include "../../../test/runner/shared_ordinary_session_test_support.hpp"
#include "../../source/runner/producer/producer_report.hpp"
#include "../../source/runner/training/training_request.hpp"
#include "../optimizer/optimizer_test_support.hpp"
#include "../optimizer/transaction_test_support.hpp"
#include "device_port.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/kokkos/runner/training.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "kamerton/runner/train_session_cursor.hpp"
#include "producer_build.hpp"
#include "train_sequence_test_support.hpp"

namespace {
namespace artifacts = kamerton::artifacts;
namespace configuration = kamerton::configuration;
namespace engine = kamerton::kokkos::engine;
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace protocol = kamerton::contracts::protocol;
namespace runner = kamerton::kokkos::runner;
namespace session = kamerton::runner::ordinary_session;
namespace session_support = kamerton::test::ordinary_session_support;
namespace support = kamerton::kokkos::runner::train_sequence_support;
namespace wire = protocol::detail;

const artifacts::ArtifactPayload &
find_output(const runner::ExecutionResult &result, std::string_view name) {
  const auto found =
      std::ranges::find_if(result.outputs(), [&](const auto &item) {
        return item.reference().name() == name;
      });
  REQUIRE(found != result.outputs().end());
  return *found;
}

struct ParityResults final {
  const runner::ExecutionResult &cyclic;
  const runner::ExecutionResult &unrolled;
};

void verify_cyclic_report_and_producer(
    const support::InitialStateBundle &bundle, ParityResults results,
    support::UnrolledRequestCounts counts) {
  const auto cyclic_doc =
      wire::parse_protocol_json(results.cyclic.report_bytes());
  const auto unrolled_doc =
      wire::parse_protocol_json(results.unrolled.report_bytes());
  const auto &cyclic_prov = kamerton::test::required_object(
      wire::require_object(cyclic_doc, "cyclic"), "provenance", "cyclic");
  const auto &unrolled_prov = kamerton::test::required_object(
      wire::require_object(unrolled_doc, "unrolled"), "provenance", "unrolled");
  const auto &cyclic_steps =
      kamerton::test::required_array(cyclic_prov, "train_steps", "provenance");
  const auto &unrolled_steps = kamerton::test::required_array(
      unrolled_prov, "train_steps", "provenance");
  REQUIRE(cyclic_steps.size() == 1U);
  REQUIRE(unrolled_steps.size() == counts.total_steps);
  const auto &c_last = wire::require_object(cyclic_steps.front(), "c_step");
  const auto &u_last = wire::require_object(unrolled_steps.back(), "u_step");
  const std::string expected_ord =
      support::step_ordinal((counts.total_steps - 1U) % counts.pair_count);
  CHECK(wire::require_string(wire::required(c_last, "step_ordinal", "c_step"),
                             "ordinal") == expected_ord);
  CHECK(wire::canonicalize_protocol_json(
            wire::required(c_last, "loss", "c_step")) ==
        wire::canonicalize_protocol_json(
            wire::required(u_last, "loss", "u_step")));
  CHECK(
      wire::require_string(
          wire::required(c_last, "incoming_parameter_generation_id", "c_step"),
          "in") ==
      wire::require_string(
          wire::required(u_last, "incoming_parameter_generation_id", "u_step"),
          "in"));
  CHECK(
      wire::require_string(
          wire::required(c_last, "outgoing_parameter_generation_id", "c_step"),
          "out") ==
      wire::require_string(
          wire::required(u_last, "outgoing_parameter_generation_id", "u_step"),
          "out"));
  const auto &next_params = find_output(results.cyclic, "next_parameters");
  auto fresh_owner = engine::load_parameters(
      bundle.admitted, next_params.bytes(), next_params.reference().sha256());
  const std::array downstream_inputs{
      fixture::renamed(next_params, "parameters"),
      fixture::payload(
          "parameter_state_report",
          std::vector<std::byte>(results.cyclic.report_bytes().begin(),
                                 results.cyclic.report_bytes().end())),
  };
  CHECK_NOTHROW(static_cast<void>(runner::detail::admit_parameter_producer(
      downstream_inputs, fresh_owner, true)));
}

void verify_cyclic_parity(const support::InitialStateBundle &bundle,
                          configuration::NumericDataType dtype,
                          support::CyclicRequestCounts counts,
                          std::span<const std::uint32_t> chunks) {
  std::size_t total_steps = 0U;
  for (const auto count : chunks) {
    total_steps += count;
  }
  const auto cyclic = support::make_cyclic_request(bundle, dtype, counts);
  const auto unrolled = support::make_unrolled_request(
      bundle, dtype,
      {.total_steps = total_steps, .pair_count = counts.pair_count});
  const auto admitted_schedule = kamerton::runner::admit_cyclic_train_schedule(
      cyclic.request,
      [&](const protocol::ArtifactReference &)
          -> const artifacts::ArtifactPayload & {
        return cyclic.inputs[bundle.shared_inputs.size()];
      });
  auto prepared = runner::detail::prepare_train(
      cyclic.request, bundle.admitted, cyclic.inputs,
      kamerton::runner::TrainSchedule::cyclic_session(admitted_schedule));
  CHECK(prepared->work_limit() == counts.step_limit);
  optimizer::detail::reset_device_port_instrumentation_for_testing();
  std::uint64_t expected_completed = 0U;
  const auto cyclic_run_d2h = support::measure_device_to_host_copies([&] {
    for (const auto count : chunks) {
      CHECK(prepared->run(count) == expected_completed + count);
      expected_completed += count;
    }
  });
  opt_support::require_transfer_counts(0U, 0U);
  const auto cyclic_result = prepared->finish();

  auto unrolled_prepared = runner::detail::prepare_train(
      unrolled.request, bundle.admitted, unrolled.inputs,
      kamerton::runner::TrainSchedule::fixed_session());
  const auto unrolled_run_d2h = support::measure_device_to_host_copies([&] {
    CHECK(unrolled_prepared->run(static_cast<std::uint32_t>(total_steps)) ==
          total_steps);
  });
  const auto unrolled_result = unrolled_prepared->finish();
  // Transfer-level Kokkos deep_copy proof: when DeviceMemorySpace is separate
  // from HostSpace (HIP), cyclic RUN omits all total_steps per-step binary32
  // scalar loss downloads compared with unrolled RUN; when DeviceMemorySpace is
  // HostSpace (OpenMP), create_mirror_view_and_copy aliases without cross-space
  // transfers.
  if constexpr (!std::is_same_v<kamerton::kokkos::backend::DeviceMemorySpace,
                                Kokkos::HostSpace>) {
    CHECK(unrolled_run_d2h.transfers == cyclic_run_d2h.transfers + total_steps);
    CHECK(unrolled_run_d2h.bytes ==
          cyclic_run_d2h.bytes + (total_steps * sizeof(float)));
  } else {
    CHECK(unrolled_run_d2h.transfers == 0U);
    CHECK(cyclic_run_d2h.transfers == 0U);
    CHECK(unrolled_run_d2h.bytes == 0U);
    CHECK(cyclic_run_d2h.bytes == 0U);
  }
  REQUIRE(cyclic_result.exit_code() == 0U);
  REQUIRE(unrolled_result.exit_code() == 0U);
  for (const auto role : support::next_state_roles) {
    CAPTURE(role);
    CHECK(std::ranges::equal(find_output(cyclic_result, role).bytes(),
                             find_output(unrolled_result, role).bytes()));
  }
  verify_cyclic_report_and_producer(
      bundle, {.cyclic = cyclic_result, .unrolled = unrolled_result},
      {.total_steps = total_steps, .pair_count = counts.pair_count});
}

TEST_CASE("Should match unrolled ordinary training bit-for-bit when Kokkos "
          "cyclic train session finishes on K=1, pair zero, or nonzero pair") {
  // Given: distinct training bundles across both losses, both dtypes, and both
  // optimizer variants.
  struct CaseSpec final {
    std::string_view label;
    configuration::NumericDataType dtype;
    configuration::OptimizerVariant variant;
    configuration::LossIdentity loss;
  };
  const std::array specs{
      CaseSpec{.label = "fp32_adamw32_mse",
               .dtype = configuration::NumericDataType::fp32,
               .variant = configuration::OptimizerVariant::adamw32,
               .loss = configuration::LossIdentity::mean_squared_error},
      CaseSpec{.label = "bf16_q8_ce",
               .dtype = configuration::NumericDataType::bf16,
               .variant =
                   configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
               .loss = configuration::LossIdentity::softmax_cross_entropy},
  };
  const std::array<std::uint32_t, 2U> pair_zero_chunks{2U, 3U};
  const std::array<std::uint32_t, 2U> pair_one_chunks{1U, 3U};
  const std::array<std::uint32_t, 2U> single_pair_chunks{2U, 1U};
  for (const auto &spec : specs) {
    CAPTURE(spec.label);
    const auto bundle =
        support::make_bundle(spec.dtype, spec.variant, spec.loss);
    // When: early FINISH executes on pair 0 (5 steps under L=2147483647),
    // nonzero pair 1 (4 steps under L=6), and K=1 (3 steps under L=4).
    // Then: all match unrolled ordinary train bit-for-bit and skip per-step
    // scalar loss downloads at the Kokkos deep_copy layer.
    verify_cyclic_parity(
        bundle, spec.dtype,
        {.step_limit = protocol::maximum_train_session_work, .pair_count = 2U},
        pair_zero_chunks);
    verify_cyclic_parity(bundle, spec.dtype,
                         {.step_limit = 6U, .pair_count = 2U}, pair_one_chunks);
    verify_cyclic_parity(bundle, spec.dtype,
                         {.step_limit = 4U, .pair_count = 1U},
                         single_pair_chunks);
  }
}

TEST_CASE("Should enforce unified cyclic lifecycle and single-loss finish "
          "download when Kokkos owners execute") {
  // Given: a valid cyclic train session bundle with K=2 and L=3.
  const auto bundle =
      support::make_bundle(configuration::NumericDataType::fp32,
                           configuration::OptimizerVariant::adamw32,
                           configuration::LossIdentity::mean_squared_error);
  const auto cyclic = support::make_cyclic_request(
      bundle, configuration::NumericDataType::fp32, {.step_limit = 3U});
  const auto admitted_schedule = kamerton::runner::admit_cyclic_train_schedule(
      cyclic.request,
      [&](const protocol::ArtifactReference &)
          -> const artifacts::ArtifactPayload & {
        return cyclic.inputs[bundle.shared_inputs.size()];
      });
  const auto schedule =
      kamerton::runner::TrainSchedule::cyclic_session(admitted_schedule);
  // When: zero-step FINISH, zero-count RUN, over-long RUN (non-retiring,
  // matching HIP), and double FINISH execute on cyclic PreparedTrain owners.
  auto owner = runner::detail::prepare_train(cyclic.request, bundle.admitted,
                                             cyclic.inputs, schedule);
  // Then: invalid counts refuse without retiring valid pending work, while
  // zero-step and post-publication FINISH refuse with the shared message.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(owner->finish()),
      "train publication requires a valid live completed prefix",
      runner::RunnerError);
  CHECK_THROWS_WITH_AS(static_cast<void>(owner->run(0U)),
                       "train requires a live nonempty remaining prefix",
                       runner::RunnerError);
  CHECK(owner->run(1U) == 1U);
  CHECK_THROWS_WITH_AS(static_cast<void>(owner->run(3U)),
                       "train requires a live nonempty remaining prefix",
                       runner::RunnerError);
  CHECK(owner->finish().exit_code() == 0U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(owner->finish()),
      "train publication requires a valid live completed prefix",
      runner::RunnerError);

  // Direct ResidentTrainingOwner check: finish_cyclic downloads exactly one
  // binary32 scalar loss (1 transfer, 4 bytes) and both modes refuse wrong-mode
  // calls and mismatched pair inventories.
  auto make_direct_state = [&] {
    auto model = engine::initialize(
        bundle.admitted, configuration::test_support::initialization(37U));
    auto state = optimizer::create_state(
        bundle.admitted.model_configuration(),
        *bundle.admitted.optimizer_configuration(), model.parameter_registry());
    return std::pair{std::move(model), std::move(state)};
  };
  const optimizer::OptimizerFreezeSelection freeze{
      std::vector<std::uint64_t>{}};
  auto pair0 = runner::detail::read_training_sources(
      bundle.admitted, bundle.pair_inputs[0U], bundle.pair_targets[0U]);
  std::vector<runner::TrainingBatch> pairs{{
      .input = pair0.input_view(),
      .target = pair0.target_view(),
      .batch_identity = "cyclic.pair0",
      .transaction_identity =
          optimizer::test_support::synthetic_transaction("cyclic.pair0"),
  }};
  {
    auto [fixed_model, fixed_state] = make_direct_state();
    runner::ResidentTrainingOwner fixed_owner(bundle.admitted,
                                              std::move(fixed_model),
                                              std::move(fixed_state), freeze);
    CHECK_THROWS_WITH_AS(fixed_owner.run_cyclic(1U),
                         "cyclic train requires a cyclic resident owner",
                         runner::TrainingError);
    CHECK_THROWS_WITH_AS(static_cast<void>(fixed_owner.finish_cyclic()),
                         "cyclic train requires a cyclic resident owner",
                         runner::TrainingError);
  }
  {
    auto [bad_model, bad_state] = make_direct_state();
    kamerton::runner::TrainSessionCursor two_pair_cursor(
        {.pair_count = 2U, .step_limit = 3U, .initial_update_count = 0U});
    CHECK_THROWS_WITH_AS(
        static_cast<void>(runner::ResidentTrainingOwner(
            bundle.admitted, std::move(bad_model), std::move(bad_state), freeze,
            pairs, two_pair_cursor)),
        "cyclic train requires bound pairs matching the cursor",
        runner::TrainingError);
  }
  auto [resident_model, resident_state] = make_direct_state();
  kamerton::runner::TrainSessionCursor cursor(
      {.pair_count = 1U, .step_limit = 3U, .initial_update_count = 0U});
  runner::ResidentTrainingOwner direct_owner(
      bundle.admitted, std::move(resident_model), std::move(resident_state),
      freeze, pairs, cursor);
  CHECK_THROWS_WITH_AS(direct_owner.run(pairs),
                       "resident train requires a live owner and nonempty work",
                       runner::TrainingError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(direct_owner.finish()),
      "resident train publication requires completed live work",
      runner::TrainingError);
  direct_owner.run_cyclic(2U);
  std::optional<runner::CyclicTrainingResult> direct_result;
  const auto finish_d2h = support::measure_device_to_host_copies(
      [&] { direct_result.emplace(direct_owner.finish_cyclic()); });
  if constexpr (!std::is_same_v<kamerton::kokkos::backend::DeviceMemorySpace,
                                Kokkos::HostSpace>) {
    CHECK(finish_d2h.transfers == 1U);
    CHECK(finish_d2h.bytes == sizeof(float));
  } else {
    CHECK(finish_d2h.transfers == 0U);
    CHECK(finish_d2h.bytes == 0U);
  }
  CHECK(direct_result->optimizer_state.cohort_ages().update_count() == 2U);
  CHECK_THROWS_WITH_AS(direct_owner.run_cyclic(1U),
                       "resident train requires a live owner and nonempty work",
                       runner::TrainingError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(direct_owner.finish_cyclic()),
      "resident train publication requires completed live work",
      runner::TrainingError);
}

TEST_CASE("Should match unrolled training over pipes when the real Kokkos "
          "executable runs a cyclic train session") {
  // Given: authentic K=2 cyclic train inputs and source-binding on disk for
  // L=6 alongside the unrolled 3-step reference result.
  const auto bundle =
      support::make_bundle(configuration::NumericDataType::fp32,
                           configuration::OptimizerVariant::adamw32,
                           configuration::LossIdentity::mean_squared_error);
  const auto cyclic = support::make_cyclic_request(
      bundle, configuration::NumericDataType::fp32, {.step_limit = 6U});
  const auto unrolled = support::make_unrolled_request(
      bundle, configuration::NumericDataType::fp32, {.total_steps = 3U});
  const auto expected = runner::detail::train_request(
      unrolled.request, bundle.admitted, unrolled.inputs);
  const auto root =
      fixture::process::case_directory("kokkos-cyclic-positive-pipe");
  std::filesystem::create_directory(root / "inputs");
  for (const auto &item : cyclic.inputs) {
    fixture::process::write_fixture(root / item.reference().path(),
                                    item.bytes());
  }
  const auto source_ref =
      session_support::write_compiled_source_binding_reference(
          root, runner::detail::build::tree, runner::detail::build::roots);
  session_support::MemorySessionChannel wire_in;
  wire_in.control(
      R"({"kind":"open","request":)" +
      session_support::bytes_to_string(cyclic.canonical_bytes) +
      R"(,"sequence":0,"session_id":"0123456789abcdef0123456789abcdef","session_work_limit":6})");
  wire_in.control(R"({"kind":"run","sequence":1,"work_count":2})");
  wire_in.control(R"({"kind":"run","sequence":2,"work_count":1})");
  wire_in.control(R"({"kind":"finish","sequence":3})");
  // When: the real kamerton-engine-cpp_kokkos binary serves OPEN L=6, RUN 2,
  // RUN 1, early FINISH over real stdin/stdout pipes via async-signal-safe
  // execve (safe after Kokkos::ScopeGuard / ROCm initialization).
  constexpr std::array<std::string_view, 4U> session_args{
      "train", "--session", "--report", "outputs/report.json"};
  const auto pipe_outcome = session_support::exec_session_over_pipes({
      .root = root,
      .source_ref_json = source_ref,
      .wire_input = wire_in.input,
      .executable = KAMERTON_RUNNER_EXECUTABLE,
      .arguments = session_args,
  });
  // Then: exit 0, four ordered wire frames (ready, completed 2/2, completed
  // 1/3, finished 3), and all four committed artifacts match unrolled 3-step
  // training bit-for-bit.
  REQUIRE(pipe_outcome.exit_code == 0);
  session_support::MemorySessionChannel wire_out;
  wire_out.input = pipe_outcome.stdout_bytes;
  std::vector<wire::JsonValue> frames;
  while (wire_out.position < wire_out.input.size()) {
    frames.push_back(wire::parse_protocol_json(session::read_frame(wire_out)));
  }
  REQUIRE(frames.size() == 4U);
  CHECK(session::detail::text(wire::require_object(frames[0U], "f0"), "kind") ==
        "ready");
  CHECK(session::detail::integer(wire::require_object(frames[1U], "f1"),
                                 "completed_total_work") == 2U);
  CHECK(session::detail::integer(wire::require_object(frames[2U], "f2"),
                                 "completed_total_work") == 3U);
  CHECK(session::detail::text(wire::require_object(frames[3U], "f3"), "kind") ==
        "finished");
  CHECK(session::detail::integer(wire::require_object(frames[3U], "f3"),
                                 "completed_total_work") == 3U);
  for (const auto role : support::next_state_roles) {
    const auto &expected_payload = find_output(expected, role);
    const auto observed_bytes = kamerton::artifacts::read_bounded_file(
        root / expected_payload.reference().path(),
        fixture::maximum_fixture_bytes);
    CHECK(std::ranges::equal(observed_bytes, expected_payload.bytes()));
  }
}

} // namespace
