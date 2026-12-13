#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/engine/engine_internal.hpp"
#include "../../../source/optimizer/optimizer_internal.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "../training/train_device_test_support.hpp"
#include "../training/train_step_test_support.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

// The gfx1151 train-step (device-resident optimizer) runs through the ordinary
// application. These cases run in-process and start no child, after the
// gpu_backward cases in file order. An executable without HIP refuses the same
// request with exit 5 (capability_process_tests.cpp).

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace graph = runner::graph_process_test_support;
namespace training = runner::train_step_test_support;
namespace support = runner::test_support;
using native::expect;

/** A width-64 row (q8-eligible 64x64 projections for the hybrid variant) that
 * freezes one input and one block-normalization cohort. */
constexpr std::string_view frozen_cohorts =
    R"({"frozen_cohort_ordinals":["1","64"]})";

[[nodiscard]] training::TrainingCase row_for(std::string_view optimizer) {
  return {.bf16 = true,
          .loss = "mean_squared_error",
          .optimizer = optimizer,
          .width = 64U};
}

/** The ordinary train-step request under the admitted gfx1151 identity. */
[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest
device_request(const training::TrainingFixture &fixture) {
  return ::kamerton::contracts::protocol::parse_request(support::bytes(
      graph::on_device(training::train_step_request(fixture, true))));
}

namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace pack = kamerton::tensorpack;
namespace data = kamerton::dtypes;

[[nodiscard]] const ::kamerton::artifacts::ArtifactPayload &
output(std::span<const ::kamerton::artifacts::ArtifactPayload> outputs,
       std::string_view name) {
  return training::named(outputs, name);
}

[[nodiscard]] std::vector<float> words_of(const pack::TensorRecord &record) {
  std::vector<float> values;
  const auto payload = record.payload();
  for (std::size_t offset = 0U; offset < payload.size(); offset += 4U) {
    std::array<std::byte, 4U> word{};
    for (std::size_t byte = 0U; byte < 4U; ++byte) {
      word.at(byte) = payload[offset + byte];
    }
    values.push_back(std::bit_cast<float>(word));
  }
  return values;
}

/** The published device gradients bound to the incoming parameters. */
[[nodiscard]] engine::GradientRegistry
published_gradients(std::span<const std::byte> snapshot,
                    const engine::ParameterRegistry &parameters) {
  constexpr std::uint64_t maximum_bytes = 16ULL * 1024ULL * 1024ULL;
  const pack::ResourceBudget budget{.maximum_file_bytes = maximum_bytes,
                                    .maximum_tensor_count = 64U,
                                    .maximum_total_payload_bytes =
                                        maximum_bytes};
  const auto records = pack::read_tensor_pack(
      snapshot, pack::hash_tensor_pack(snapshot), budget);
  std::vector<engine::GradientRegistryEntry> entries;
  for (const auto &entry : parameters.entries()) {
    const auto *record = records.find(entry.canonical_name());
    expect(record != nullptr, "gradient snapshot omitted a parameter");
    entries.push_back(engine::detail::GradientRegistryBuilder::entry(
        entry.canonical_name(),
        data::OwnedTensor<float>(words_of(*record), entry.shape())));
  }
  return engine::detail::GradientRegistryBuilder::build(parameters,
                                                        std::move(entries));
}

/** Isolated device optimizer step on the published gradient snapshot, plus
 * exact verification of frozen cohorts and cohort age beta-product words. */
[[nodiscard]] std::array<std::vector<std::byte>, 2U>
isolated_device_step_on_published_gradients(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const training::TrainingFixture &fixture,
    std::span<const ::kamerton::artifacts::ArtifactPayload> outputs) {
  const auto configuration = detail::admit_configuration(request);
  const auto &parameters = training::named(fixture.inputs, "parameters");
  const auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                             parameters.reference().sha256());
  const auto &descriptor = training::named(fixture.inputs, "optimizer_state");
  const optimizer::OptimizerStateArtifactPayloads payloads(
      training::copy_bytes(descriptor.bytes()),
      training::copy_bytes(
          training::named(fixture.inputs, "optimizer_state_tensorpack")
              .bytes()),
      training::copy_bytes(
          training::named(fixture.inputs, "neuron_reset_ledger").bytes()));
  const auto state = optimizer::load_state(
      configuration, owner.parameter_registry(), payloads,
      optimizer::PayloadIdentity(descriptor.bytes().size(),
                                 descriptor.reference().sha256()));
  const auto gradients = published_gradients(
      output(outputs, "gradient_snapshot").bytes(), owner.parameter_registry());
  const auto candidate = training::apply_device_optimizer_step(
      configuration,
      {.input_sha256 =
           training::named(fixture.inputs, "input").reference().sha256(),
       .target_sha256 =
           training::named(fixture.inputs, "target").reference().sha256(),
       .freeze_selection_sha256 =
           training::named(fixture.inputs, "freeze_selection")
               .reference()
               .sha256()},
      owner.parameter_registry(), gradients, state.optimizer_state(),
      optimizer::OptimizerFreezeSelection({1U, 64U}));
  const std::set<std::uint64_t> frozen_set{1U, 64U};
  const auto summary =
      optimizer::optimizer_state_test_support::verify_frozen_parameter_bits(
          configuration.model_configuration(), owner.parameter_registry(),
          candidate.parameter_registry(), frozen_set,
          "frozen cohort parameter changed during device train-step");
  expect(summary.frozen_elements > 0U, "no frozen cohort elements checked");
  const auto &ages = candidate.optimizer_state().cohort_ages();
  expect(ages.update_count() == 1U, "device train-step update count differs");
  for (std::size_t cohort = 0U; cohort < ages.first_beta_product().size();
       ++cohort) {
    const bool frozen = frozen_set.contains(cohort);
    expect(std::bit_cast<std::uint32_t>(ages.first_beta_product()[cohort]) ==
               (frozen ? 0x3f80'0000U : 0x3f66'6666U),
           "device train-step first beta product differs");
    expect(std::bit_cast<std::uint32_t>(ages.second_beta_product()[cohort]) ==
               (frozen ? 0x3f80'0000U : 0x3f7f'be77U),
           "device train-step second beta product differs");
  }
  const auto next = optimizer::dump_state(
      configuration, candidate.parameter_registry(),
      optimizer::OptimizerStateAndLedger(
          candidate.optimizer_state(), state.neuron_reset_generation_ledger()));
  const auto parameters_dump = engine::dump_state(
      configuration.model_configuration(), candidate.parameter_registry());
  return {training::copy_bytes(parameters_dump.bytes()),
          training::copy_bytes(next.payloads().state_tensorpack_bytes())};
}

TEST_CASE("Should publish the device-resident train-step through the ordinary "
          "application when the gfx1151 route is admitted") {
  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    CAPTURE(optimizer);
    // Given: a complete gfx1151 train-step request, its authenticated inputs
    // and the outputs the direct internal entry point publishes for it.
    const auto fixture =
        training::training_fixture(row_for(optimizer), 7U, frozen_cohorts);
    const auto request = device_request(fixture);
    const auto direct = detail::execute_train_step_request(
        request, detail::admit_configuration(request), fixture.inputs);
    const auto entries = detail::device_train_step_entries();
    const auto programs = kamerton::hip::backend::HipOptimizerDevicePort::
        process_program_executions();
    // When: the ordinary in-process application executes it.
    const auto result = runner::execute_request(request, fixture.inputs);
    // Then: it succeeds through the device route and its optimizer programs,
    // the report authenticates, every output equals the direct call's bytes,
    // and the next state matches isolated device apply on the published
    // gradients with exact frozen-cohort bit and cohort-age invariants.
    const std::uint64_t parameter_count =
        kamerton::configuration::plan_parameter_shapes(
            detail::admit_configuration(request).model_configuration())
            .size();
    expect(result.exit_code() == 0U,
           "the ordinary gfx1151 train-step did not succeed");
    detail::authenticate_report(request, result);
    expect(detail::device_train_step_entries() == entries + 1U,
           "the ordinary request did not enter the device train-step route");
    expect(kamerton::hip::backend::HipOptimizerDevicePort::
                   process_program_executions() ==
               programs + 1U + parameter_count,
           "the ordinary request did not run its device optimizer programs");
    expect(result.outputs().size() == direct.graph.outputs.size(),
           "the ordinary train-step published a different output set");
    for (const auto &published : result.outputs()) {
      const auto &name = published.reference().name();
      CAPTURE(name);
      expect(
          training::copy_bytes(published.bytes()) ==
              training::copy_bytes(output(direct.graph.outputs, name).bytes()),
          "an ordinary output differs from the direct internal call");
    }
    const auto expected = isolated_device_step_on_published_gradients(
        request, fixture, result.outputs());
    expect(training::copy_bytes(
               output(result.outputs(), "next_parameters").bytes()) ==
               expected[0U],
           "ordinary next_parameters differ from isolated device apply");
    expect(training::copy_bytes(
               output(result.outputs(), "next_optimizer_state_tensorpack")
                   .bytes()) == expected[1U],
           "ordinary next optimizer state differs from isolated device apply");
  }
}

TEST_CASE("Should match isolated device apply on its own gradients when the "
          "assembled gfx1151 route is entered directly") {
  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    CAPTURE(optimizer);
    // Given: the same request executed through the internal train-step entry.
    const auto fixture =
        training::training_fixture(row_for(optimizer), 7U, frozen_cohorts);
    const auto request = device_request(fixture);
    const auto configuration = detail::admit_configuration(request);
    const auto entries = detail::device_train_step_entries();
    const auto programs = kamerton::hip::backend::HipOptimizerDevicePort::
        process_program_executions();
    // When: the internal train-step entry point runs it directly.
    const auto trained = detail::execute_train_step_request(
        request, configuration, fixture.inputs);
    // Then: the device route ran once with one products program and one
    // program per parameter, and its published state matches isolated device
    // apply on the published gradients with exact frozen-cohort invariants.
    const std::uint64_t parameter_count =
        kamerton::configuration::plan_parameter_shapes(
            configuration.model_configuration())
            .size();
    expect(detail::device_train_step_entries() == entries + 1U,
           "the direct call did not enter the device train-step route");
    expect(kamerton::hip::backend::HipOptimizerDevicePort::
                   process_program_executions() ==
               programs + 1U + parameter_count,
           "the device route did not run its optimizer programs");
    const auto expected = isolated_device_step_on_published_gradients(
        request, fixture, trained.graph.outputs);
    expect(training::copy_bytes(
               output(trained.graph.outputs, "next_parameters").bytes()) ==
               expected[0U],
           "device next_parameters differ from isolated device apply");
    expect(training::copy_bytes(
               output(trained.graph.outputs, "next_optimizer_state_tensorpack")
                   .bytes()) == expected[1U],
           "device next optimizer state differs from isolated device apply");
  }
}

} // namespace
