#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "train_device_test_support.hpp"
#include "train_step_test_support.hpp"
#include "train_test_support.hpp"

namespace kamerton::hip::runner::train_process_test_support {

using namespace kamerton::hip::runner::process_test_aliases;

namespace optimizer = kamerton::hip::optimizer;
namespace data = kamerton::dtypes;
namespace tensorpack = kamerton::tensorpack;
namespace support = runner::test_support;
namespace training = runner::train_step_test_support;
namespace train = runner::train_test_support;

using surgery::element;
using surgery::report_of;

inline constexpr std::array<std::string_view, 4U> final_state_roles{
    "next_parameters", "next_optimizer_state_tensorpack",
    "next_optimizer_state", "next_neuron_reset_ledger"};

[[nodiscard]] inline const std::string &text(const json::JsonValue &value) {
  return surgery::text_value(value);
}

/** One ordinary train process over the given physical input order. */
[[nodiscard]] inline std::filesystem::path
run_train(const training::TrainingCase &row, const train::TrainFixture &fixture,
          std::span<const std::size_t> step_order = {}, int expected_exit = 0) {
  const auto inputs = train::request_inputs(fixture, step_order);
  return process::run_process_case(
      "train", "train", train::train_request(fixture, row.bf16, inputs), inputs,
      expected_exit, "ordinary train process exit class differs");
}

/** The source values and content identity of one native step. */
struct NativeStep final {
  std::vector<float> input;
  std::vector<float> regression;
  std::vector<std::uint32_t> classes;
  std::string input_sha256;
  std::string target_sha256;
};

[[nodiscard]] inline std::vector<NativeStep>
native_steps(const training::TrainingCase &row,
             const train::TrainFixture &fixture) {
  std::vector<NativeStep> steps;
  for (std::size_t step = 0U; step * 2U < fixture.steps.size(); ++step) {
    const auto pack = [&](std::size_t index) {
      const auto bytes = fixture.steps.at(index).bytes();
      return tensorpack::read_tensor_pack(
          bytes, tensorpack::hash_tensor_pack(bytes), process::budget);
    };
    const auto input_pack = pack(2U * step);
    const auto target_pack = pack((2U * step) + 1U);
    NativeStep native_step{
        .input = {},
        .regression = {},
        .classes = {},
        .input_sha256 = fixture.steps.at(2U * step).reference().sha256(),
        .target_sha256 =
            fixture.steps.at((2U * step) + 1U).reference().sha256()};
    const auto words = [](const tensorpack::TensorRecord &record) {
      std::vector<std::uint32_t> values;
      const auto payload = record.payload();
      for (std::size_t offset = 0U; offset < payload.size(); offset += 4U) {
        std::uint32_t word = 0U;
        for (std::size_t byte = 0U; byte < 4U; ++byte) {
          word |= std::to_integer<std::uint32_t>(payload[offset + byte])
                  << (8U * byte);
        }
        values.push_back(word);
      }
      return values;
    };
    for (const auto word : words(input_pack.records().front())) {
      native_step.input.push_back(std::bit_cast<float>(word));
    }
    for (const auto word : words(target_pack.records().front())) {
      if (row.loss == "mean_squared_error") {
        native_step.regression.push_back(std::bit_cast<float>(word));
      } else {
        native_step.classes.push_back(word);
      }
    }
    steps.push_back(std::move(native_step));
  }
  return steps;
}

/** The final state, per-step losses and generation chain of the same native
 * composition (native/process parity; not an independent numerical oracle). */
struct NativeTrain final {
  std::array<std::vector<std::byte>, 4U> final_state;
  std::vector<std::uint32_t> loss_bits;
  std::vector<std::string> generations;
};

[[nodiscard]] inline NativeTrain
native_train(const training::TrainingCase &row,
             const train::TrainFixture &fixture, bool reversed = false) {
  auto loaded =
      training::load_owner_and_state(fixture.configuration, fixture.shared);
  const auto &configuration = loaded.configuration;
  auto &owner = loaded.owner;
  const auto &initial = loaded.state;
  const auto &freeze_selection =
      training::named(fixture.shared, "freeze_selection");
  auto state = initial.optimizer_state();
  auto steps = native_steps(row, fixture);
  if (reversed) {
    std::ranges::reverse(steps);
  }
  NativeTrain result{
      .final_state = {},
      .loss_bits = {},
      .generations = {
          owner.parameter_registry().generation_identity().value()}};
  for (const auto &step : steps) {
    const auto source = training::input_tensor_view(step.input, row.width);
    const engine::GraphTarget target =
        row.loss == "mean_squared_error"
            ? engine::GraphTarget(
                  training::regression_target_view(step.regression))
            : engine::GraphTarget(data::TensorView<std::uint32_t>::contiguous(
                  step.classes, ::kamerton::configuration::TensorShape(
                                    std::array<std::uint64_t, 1U>{1U})));
    const auto native_step = training::native_device_step(
        configuration, owner, source, target,
        {.input_sha256 = step.input_sha256,
         .target_sha256 = step.target_sha256,
         .freeze_selection_sha256 = freeze_selection.reference().sha256()},
        state, optimizer::OptimizerFreezeSelection({}));
    result.loss_bits.push_back(std::bit_cast<std::uint32_t>(native_step.loss));
    const auto &candidate = native_step.candidate;
    const auto dumped = engine::dump_state(configuration.model_configuration(),
                                           candidate.parameter_registry());
    engine::load_state(owner, dumped.bytes(), dumped.artifact());
    state = candidate.optimizer_state();
    result.generations.push_back(
        owner.parameter_registry().generation_identity().value());
  }
  const auto parameters = engine::dump_state(owner);
  const auto next = optimizer::dump_state(
      configuration, owner.parameter_registry(),
      optimizer::OptimizerStateAndLedger(
          state, initial.neuron_reset_generation_ledger()));
  result.final_state = {
      training::copy_bytes(parameters.bytes()),
      training::copy_bytes(next.payloads().state_tensorpack_bytes()),
      training::copy_bytes(next.payloads().descriptor_bytes()),
      training::copy_bytes(
          next.payloads().neuron_reset_generation_ledger_bytes())};
  return result;
}

inline void
expect_final_state(const std::filesystem::path &directory,
                   const std::array<std::vector<std::byte>, 4U> &expected) {
  for (std::size_t index = 0U; index < final_state_roles.size(); ++index) {
    CAPTURE(final_state_roles[index]);
    expect(published(directory, final_state_roles[index]) == expected[index],
           "train final state differs from the expected composition");
  }
}

/** The binary32 loss a train step record carries; the JSON number must be
 * the exact widening of that binary32 value. */
[[nodiscard]] inline std::uint32_t
record_loss_bits(const json::JsonValue &record) {
  const double value =
      std::get<json::JsonNumber>(member(record, "loss").storage).value;
  const auto narrowed = static_cast<float>(value);
  expect(static_cast<double>(narrowed) == value,
         "train loss is not an exact binary32 widening");
  return std::bit_cast<std::uint32_t>(narrowed);
}

inline void expect_train_report(const std::filesystem::path &directory,
                                const train::TrainFixture &fixture,
                                const NativeTrain &expected) {
  const auto report = report_of(directory);
  const auto &provenance = member(report, "provenance");
  const auto &steps = std::get<json::JsonValue::Array>(
      member(provenance, "train_steps").storage);
  const auto &evidence = member(provenance, "update_evidence");
  expect(steps.size() == expected.loss_bits.size() &&
             std::get<json::JsonValue::Array>(
                 member(provenance, "snapshots").storage)
                 .empty(),
         "train must report one record per step and no private snapshot");
  for (std::size_t index = 0U; index < steps.size(); ++index) {
    CAPTURE(index);
    const auto &record = steps[index];
    expect(
        text(member(record, "step_ordinal")) == train::ordinal(index) &&
            text(member(member(record, "input_artifact_identity"), "sha256")) ==
                fixture.steps.at(2U * index).reference().sha256() &&
            text(
                member(member(record, "target_artifact_identity"), "sha256")) ==
                fixture.steps.at((2U * index) + 1U).reference().sha256(),
        "train step record does not bind its ordered step artifacts");
    expect(record_loss_bits(record) == expected.loss_bits[index],
           "train step loss differs from the native step");
    expect(text(member(record, "incoming_parameter_generation_id")) ==
                   expected.generations[index] &&
               text(member(record, "outgoing_parameter_generation_id")) ==
                   expected.generations[index + 1U],
           "train generation chain differs from the native chain");
  }
  expect(
      text(member(member(evidence, "before"), "update_count")) == "0" &&
          text(member(member(evidence, "after"), "update_count")) ==
              std::to_string(steps.size()) &&
          text(member(member(evidence, "after"), "parameter_generation_id")) ==
              expected.generations.back(),
      "train update evidence does not join its final step");
  expect(text(member(provenance, "source_state_configuration_sha256")) ==
             kamerton::cryptography::sha256_hex(
                 support::bytes(fixture.initial_configuration)),
         "train did not preserve the source state configuration");
  const auto descriptor =
      json::parse_protocol_json(published(directory, "next_optimizer_state"));
  expect(text(member(descriptor, "configuration_sha256")) ==
             kamerton::cryptography::sha256_hex(
                 support::bytes(fixture.configuration)),
         "the fresh target state does not own the request configuration");
}

[[nodiscard]] inline ::kamerton::contracts::protocol::RunnerRequest
parsed(const train::TrainFixture &fixture, bool bf16,
       std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return ::kamerton::contracts::protocol::parse_request(
      support::bytes(train::train_request(fixture, bf16, inputs)));
}

using ReportEdit = void (*)(json::JsonValue &);

struct ReaderRow final {
  std::string_view case_id;
  ReportEdit edit;
};

[[nodiscard]] inline json::JsonValue &steps_of(json::JsonValue &report) {
  return member(member(report, "provenance"), "train_steps");
}

} // namespace kamerton::hip::runner::train_process_test_support
