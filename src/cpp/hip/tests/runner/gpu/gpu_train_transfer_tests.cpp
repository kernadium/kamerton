#include "doctest/doctest.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <string_view>
#include <variant>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/runner/forward_internal.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "../graph_process_test_support.hpp"
#include "../training/train_test_support.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace train = runner::train_test_support;
namespace graph = runner::graph_process_test_support;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace backend = kamerton::hip::backend;
namespace data = kamerton::dtypes;
using Kind = backend::DeviceTransferKind;

std::uint64_t moved(const backend::DeviceTransferLedger &before,
                    const backend::DeviceTransferLedger &after, Kind kind) {
  const auto index = static_cast<std::size_t>(kind);
  return after.byte_count.at(index) - before.byte_count.at(index);
}

/** OPTIMIZER_DEVICE_OFFLOAD on the actual runner sequence, including graph
 * staging. Counts derive from the graph: forward B+5 words (loss included),
 * reverse B+4 status words, plus one BF16 conversion status word for each
 * uploaded parameter, input, and FP32 MSE target. */
bool resident_only(const detail::DeviceTrainSequence &sequence,
                   const engine::ParameterRegistry &parameters,
                   const train::training::TrainingCase &row, std::size_t blocks,
                   std::string_view observation) {
  std::uint64_t parameter_bytes = 0U;
  for (const auto &entry : parameters.entries()) {
    parameter_bytes += entry.tensor().values().size() * sizeof(float);
  }
  bool clean = true;
  for (std::size_t step = 0U; step < sequence.transfers.size(); ++step) {
    const auto &record = sequence.transfers[step];
    const auto optimizer_bytes = [&](Kind kind) {
      return moved(record.optimizer_before, record.optimizer_after, kind);
    };
    const auto graph_bytes = [&](Kind kind) {
      return moved(record.graph_before, record.graph_after, kind);
    };
    const auto target_words = row.loss == "mean_squared_error" ? 3U : 1U;
    const auto optimizer_upload_bytes = step == 0U ? parameter_bytes : 0U;
    const auto upload_bytes = (row.width + target_words + 1U) * sizeof(float);
    const auto bf16_conversion_statuses =
        1U + parameters.entries().size() +
        (row.loss == "mean_squared_error" ? 1U : 0U);
    const auto graph_status_bytes =
        (2U * blocks + 9U + bf16_conversion_statuses) * sizeof(std::uint32_t);
    const auto optimizer_status_bytes = sizeof(std::uint32_t);
    std::cout << "resident-transfer optimizer=" << row.optimizer
              << " loss=" << row.loss << " observation=" << observation
              << " step=" << step << " blocks=" << blocks
              << " expected_optimizer_upload=" << optimizer_upload_bytes
              << " expected_graph_upload=" << upload_bytes
              << " expected_graph_download=" << graph_status_bytes
              << " expected_optimizer_status=" << optimizer_status_bytes;
    for (const auto kind :
         {Kind::state_admission_upload, Kind::checkpoint_publication_download,
          Kind::diagnostic_download, Kind::program_status_download}) {
      std::cout << " kind=" << static_cast<std::size_t>(kind)
                << " optimizer_bytes=" << optimizer_bytes(kind)
                << " graph_bytes=" << graph_bytes(kind);
    }
    std::cout << '\n';
    if (optimizer_bytes(Kind::state_admission_upload) !=
            optimizer_upload_bytes ||
        optimizer_bytes(Kind::checkpoint_publication_download) != 0U ||
        optimizer_bytes(Kind::diagnostic_download) != 0U ||
        optimizer_bytes(Kind::program_status_download) !=
            optimizer_status_bytes ||
        graph_bytes(Kind::state_admission_upload) != upload_bytes ||
        graph_bytes(Kind::diagnostic_download) != graph_status_bytes) {
      clean = false;
    }
  }
  return clean && sequence.transfers.size() == 2U;
}

void require_injected_bytes(const detail::DeviceTrainSequence &clean,
                            const detail::DeviceTrainSequence &mutated,
                            std::uint64_t payload_bytes, bool graph_boundary) {
  REQUIRE(clean.transfers.size() == 2U);
  REQUIRE(mutated.transfers.size() == 2U);
  for (std::size_t step = 0U; step < 2U; ++step) {
    const auto &baseline = clean.transfers.at(step);
    const auto &changed = mutated.transfers.at(step);
    for (const auto kind :
         {Kind::state_admission_upload, Kind::checkpoint_publication_download,
          Kind::diagnostic_download, Kind::program_status_download}) {
      const auto extra = step == 1U && (kind == Kind::state_admission_upload ||
                                        kind == Kind::diagnostic_download)
                             ? payload_bytes
                             : 0U;
      CHECK(moved(changed.optimizer_before, changed.optimizer_after, kind) ==
            moved(baseline.optimizer_before, baseline.optimizer_after, kind) +
                (graph_boundary ? 0U : extra));
      CHECK(moved(changed.graph_before, changed.graph_after, kind) ==
            moved(baseline.graph_before, baseline.graph_after, kind) +
                (graph_boundary ? extra : 0U));
    }
  }
}

[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest resident_request(
    const train::TrainFixture &files, bool bf16,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto text = train::train_request(files, bf16, inputs);
  return ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(graph::on_device(std::move(text))));
}

struct ResidentTrainingFixture final {
  train::TrainFixture files;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  ::kamerton::contracts::protocol::RunnerRequest request;
  kamerton::configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine owner;
  optimizer::OptimizerStateAndLedger state;
  optimizer::OptimizerFreezeSelection selection;
  const std::array<detail::TrainStep, 2U> steps{
      detail::TrainStep{.ordinal = "00000000",
                        .input_role = train::step_role(0U, "input"),
                        .target_role = train::step_role(0U, "target")},
      detail::TrainStep{.ordinal = "00000001",
                        .input_role = train::step_role(1U, "input"),
                        .target_role = train::step_role(1U, "target")}};
  backend::HipDeviceExecutor executor;

  explicit ResidentTrainingFixture(const train::training::TrainingCase &row)
      : files(train::train_fixture(row, 2U)),
        inputs(train::request_inputs(files)),
        request(resident_request(files, row.bf16, inputs)),
        configuration(detail::admit_configuration(request)),
        owner(engine::load_parameters(
            configuration, detail::training_input(inputs, "parameters").bytes(),
            detail::training_input(inputs, "parameters").reference().sha256())),
        state(detail::admit_producer_training_state(configuration, owner,
                                                    inputs)),
        selection(detail::admit_freeze_selection(
            detail::training_input(inputs, "freeze_selection"),
            optimizer::update_cohort_count(
                configuration.model_configuration()))) {}
};

void exercise_transfer_controls(const train::training::TrainingCase &row) {
  ResidentTrainingFixture fixture(row);
  const auto &configuration = fixture.configuration;
  const auto &inputs = fixture.inputs;
  const auto &owner = fixture.owner;
  const auto &state = fixture.state;
  const auto &selection = fixture.selection;
  const auto &steps = fixture.steps;
  auto &executor = fixture.executor;
  const auto blocks = static_cast<std::size_t>(
      configuration.model_configuration().block_count());
  REQUIRE(std::ranges::any_of(
              state.optimizer_state().parameter_states(),
              [](const auto &parameter) {
                return std::holds_alternative<optimizer::Q8MomentStorage>(
                    parameter.first_moment());
              }) == (row.optimizer != "adamw32"));
  auto &port = executor.optimizer_device_port();
  const auto execute = [&] {
    return detail::execute_device_train_sequence(configuration, inputs, owner,
                                                 state.optimizer_state(),
                                                 selection, steps, &executor);
  };
  // When: the real sequence runs cleanly, then each transfer boundary performs
  // an injected full payload download/upload (never just a synthetic counter).
  const auto clean = execute();
  port.inject_failure(backend::DevicePortFailureStage::payload_round_trip,
                      static_cast<std::uint32_t>(
                          2U + owner.parameter_registry().entries().size()));
  const auto optimizer_offload = execute();
  port.inject_failure(
      backend::DevicePortFailureStage::graph_payload_round_trip,
      static_cast<std::uint32_t>(owner.parameter_registry().entries().size()));
  const auto graph_offload = execute();
  // Then: both forbidden round trips fail the same control that admits clean
  // graph staging, and the numerical result is unchanged by either mutation.
  CHECK(resident_only(clean, owner.parameter_registry(), row, blocks, "clean"));
  CHECK_FALSE(resident_only(optimizer_offload, owner.parameter_registry(), row,
                            blocks, "optimizer_round_trip"));
  CHECK_FALSE(resident_only(graph_offload, owner.parameter_registry(), row,
                            blocks, "graph_round_trip"));
  require_injected_bytes(
      clean, optimizer_offload,
      owner.parameter_registry().entries().front().tensor().values().size() *
          sizeof(float),
      false);
  // Graph's first resident copy is the square input projection in this fixture.
  require_injected_bytes(clean, graph_offload,
                         row.width * row.width * sizeof(float), true);
  const auto serialized = [&](const detail::DeviceTrainSequence &sequence) {
    return optimizer::dump_state_tensorpack(
        configuration, sequence.candidate.parameter_registry(),
        sequence.candidate.optimizer_state());
  };
  CHECK(serialized(clean) == serialized(optimizer_offload));
  CHECK(serialized(clean) == serialized(graph_offload));
  CHECK(clean.candidate.parameter_registry().fingerprint_sha256() ==
        graph_offload.candidate.parameter_registry().fingerprint_sha256());
  // A later launch failure leaves the private source intact; a fresh sequence
  // on the same executor retries with exactly the fault-free state identity.
  const auto source_bytes = optimizer::dump_state_tensorpack(
      configuration, owner.parameter_registry(), state.optimizer_state());
  port.inject_failure(backend::DevicePortFailureStage::launch,
                      static_cast<std::uint32_t>(
                          2U + owner.parameter_registry().entries().size()));
  CHECK_THROWS_AS(static_cast<void>(execute()),
                  optimizer::device_port::DevicePortError);
  CHECK(optimizer::dump_state_tensorpack(
            configuration, owner.parameter_registry(),
            state.optimizer_state()) == source_bytes);
  const auto retry = execute();
  CHECK(resident_only(retry, owner.parameter_registry(), row, blocks, "retry"));
  CHECK(serialized(retry) == serialized(clean));
  CHECK(retry.candidate.parameter_registry().generation_identity().value() ==
        clean.candidate.parameter_registry().generation_identity().value());
  for (std::size_t step = 0U; step < clean.transfers.size(); ++step) {
    const auto &measurement = clean.transfers.at(step);
    std::cout << "resident-step optimizer=" << row.optimizer
              << " loss=" << row.loss << " step=" << step << " allocations="
              << measurement.graph_after.allocations -
                     measurement.graph_before.allocations
              << " stream_completions="
              << measurement.graph_after.stream_completions -
                     measurement.graph_before.stream_completions
              << " baseline=not_measured\n";
  }
}

TEST_CASE("Should detect physical payload offload when the actual resident "
          "train sequence is instrumented") {
  // Given: AdamW32 and genuinely q8-eligible FP32 state for both admitted
  // losses.
  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    for (const std::string_view loss :
         {"mean_squared_error", "softmax_cross_entropy"}) {
      CAPTURE(optimizer);
      CAPTURE(loss);
      // When: the real sequence runs cleanly and with both physical mutations.
      // Then: exact transfer deltas, unchanged state and resident retry are
      // pinned.
      exercise_transfer_controls(
          {.bf16 = true, .loss = loss, .optimizer = optimizer, .width = 64U});
    }
  }
}

TEST_CASE("Should preserve exact final state when resident training is split "
          "into successive chunks") {
  // Given: one authenticated two-step request and one persistent device owner.
  for (const std::string_view variant :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    CAPTURE(variant);
    const train::training::TrainingCase row{.bf16 = true,
                                            .loss = "mean_squared_error",
                                            .optimizer = variant,
                                            .width = 64U};
    ResidentTrainingFixture fixture(row);
    detail::ResidentTrainOwner chunked(fixture.configuration, fixture.owner,
                                       fixture.state.optimizer_state(),
                                       fixture.selection, &fixture.executor);
    CHECK_THROWS_AS(static_cast<void>(chunked.publish()), std::logic_error);
    CHECK_THROWS_AS(chunked.run(fixture.inputs, {}), std::logic_error);
    // When: the actual ordinary implementation runs as two separate chunks.
    chunked.run(fixture.inputs, std::span(fixture.steps).first(1U));
    chunked.run(fixture.inputs, std::span(fixture.steps).last(1U));
    const auto continued = chunked.publish();
    const auto ordinary = detail::execute_device_train_sequence(
        fixture.configuration, fixture.inputs, fixture.owner,
        fixture.state.optimizer_state(), fixture.selection, fixture.steps,
        &fixture.executor);
    // Then: both steps remain resident and final state and lineage are exact.
    CHECK(continued.records.size() == 2U);
    CHECK(continued.candidate.optimizer_state().cohort_ages().update_count() ==
          2U);
    CHECK(resident_only(
        continued, fixture.owner.parameter_registry(), row,
        static_cast<std::size_t>(
            fixture.configuration.model_configuration().block_count()),
        "split_chunks"));
    CHECK(optimizer::dump_state_tensorpack(
              fixture.configuration, continued.candidate.parameter_registry(),
              continued.candidate.optimizer_state()) ==
          optimizer::dump_state_tensorpack(
              fixture.configuration, ordinary.candidate.parameter_registry(),
              ordinary.candidate.optimizer_state()));
    CHECK(continued.candidate.parameter_registry().fingerprint_sha256() ==
          ordinary.candidate.parameter_registry().fingerprint_sha256());
    CHECK(
        continued.candidate.parameter_registry()
            .generation_identity()
            .value() ==
        ordinary.candidate.parameter_registry().generation_identity().value());
  }
}

TEST_CASE("Should refuse publication and further work when a resident training "
          "chunk fails") {
  // Given: an admitted owner has completed one unpublished training step.
  ResidentTrainingFixture fixture({.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 64U});
  detail::ResidentTrainOwner resident(fixture.configuration, fixture.owner,
                                      fixture.state.optimizer_state(),
                                      fixture.selection, &fixture.executor);
  resident.run(fixture.inputs, std::span(fixture.steps).first(1U));
  const auto source = optimizer::dump_state_tensorpack(
      fixture.configuration, fixture.owner.parameter_registry(),
      fixture.state.optimizer_state());
  // When: the next chunk fails at the actual device optimizer launch boundary.
  fixture.executor.optimizer_device_port().inject_failure(
      backend::DevicePortFailureStage::launch);
  CHECK_THROWS_AS(
      resident.run(fixture.inputs, std::span(fixture.steps).last(1U)),
      optimizer::device_port::DevicePortError);
  // Then: no successful continuation or partial publication can follow it.
  CHECK_THROWS_AS(static_cast<void>(resident.publish()), std::logic_error);
  CHECK_THROWS_AS(
      resident.run(fixture.inputs, std::span(fixture.steps).last(1U)),
      std::logic_error);
  const auto input = detail::read_source<float>(
      detail::training_input(fixture.inputs, fixture.steps.front().input_role),
      "input", detail::source_shape(fixture.configuration, "input"));
  CHECK_THROWS_AS(static_cast<void>(resident.predict(input.view())),
                  std::logic_error);
  CHECK(optimizer::dump_state_tensorpack(
            fixture.configuration, fixture.owner.parameter_registry(),
            fixture.state.optimizer_state()) == source);
}

TEST_CASE(
    "Should return actual completion when prepared training advances chunks") {
  // Given: the ordinary/session facade owns an admitted two-step train prefix.
  ResidentTrainingFixture fixture({.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 64U});
  const auto prepared = detail::prepare_train(
      fixture.request, fixture.configuration, fixture.inputs,
      kamerton::runner::TrainSchedule::fixed_session());
  // When: invalid counts are refused without retiring valid pending work.
  CHECK_THROWS_AS(static_cast<void>(prepared->run(0U)), runner::RunnerError);
  CHECK(prepared->run(1U) == 1U);
  CHECK_THROWS_AS(static_cast<void>(prepared->run(2U)), runner::RunnerError);
  CHECK(prepared->run(1U) == 2U);
  // Then: the actual complete prefix publishes once; no further run can ACK.
  CHECK_THROWS_AS(static_cast<void>(prepared->run(1U)), runner::RunnerError);
  CHECK_NOTHROW(static_cast<void>(prepared->finish()));
  CHECK_THROWS_AS(static_cast<void>(prepared->run(1U)), runner::RunnerError);
}

TEST_CASE("Should predict current device parameters when training advances a "
          "resident owner") {
  // Given: the admitted BF16 route retains one owner, masters and workspace.
  ResidentTrainingFixture fixture({.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 64U});
  const auto &requested = fixture.request.requested_execution();
  const auto &admitted = fixture.configuration.execution_configuration();
  constexpr std::string_view provider = "hipblaslt";
  constexpr auto dtype = kamerton::configuration::NumericDataType::bf16;
  CHECK(requested.target().provider_id == provider);
  CHECK(requested.data_types().compute == "bf16");
  CHECK(requested.data_types().storage == "bf16");
  CHECK(admitted.target().provider_id == provider);
  CHECK(admitted.data_types().compute == dtype);
  CHECK(admitted.data_types().storage == dtype);
  CHECK(fixture.owner.execution_configuration().target().provider_id ==
        provider);
  CHECK(fixture.owner.execution_configuration().data_types().compute == dtype);
  const auto input = detail::read_source<float>(
      detail::training_input(fixture.inputs, fixture.steps.front().input_role),
      "input", detail::source_shape(fixture.configuration, "input"));
  detail::ResidentTrainOwner resident(fixture.configuration, fixture.owner,
                                      fixture.state.optimizer_state(),
                                      fixture.selection, &fixture.executor);
  const auto before = resident.predict(input.view());
  // When: prediction, training and prediction all use that owner's live
  // state.
  resident.run(fixture.inputs, fixture.steps);
  const auto current = resident.predict(input.view());
  const auto repeated = resident.predict(input.view());
  auto published = resident.publish();
  auto [parameters, state] = std::move(published.candidate).release();
  engine::adopt_parameters(fixture.owner, std::move(parameters));
  const auto ordinary = detail::compute_device_forward(
      fixture.owner, input.view(), std::nullopt, false);
  const auto encoded = [](const engine::GraphOutput &output) {
    return std::visit(
        [](const auto &tensor) {
          return detail::encode_output("output", tensor);
        },
        output);
  };
  // Then: prediction sees the updated BF16 compute stores, not old weights.
  CHECK(std::holds_alternative<data::OwnedTensor<data::BFloat16>>(before));
  CHECK(std::holds_alternative<data::OwnedTensor<data::BFloat16>>(current));
  CHECK(std::holds_alternative<data::OwnedTensor<data::BFloat16>>(repeated));
  CHECK(std::holds_alternative<data::OwnedTensor<data::BFloat16>>(
      ordinary.prediction));
  CHECK(encoded(current) != encoded(before));
  CHECK(encoded(current) == encoded(repeated));
  CHECK(encoded(current) == encoded(ordinary.prediction));
  CHECK(resident.completed_forward_count() == 3U);
  CHECK(state.cohort_ages().update_count() == 2U);
  CHECK_THROWS_AS(static_cast<void>(resident.predict(input.view())),
                  std::logic_error);
}

} // namespace
