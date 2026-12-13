#include "../training/train_internal.hpp"
#include "device_graph_views.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include <functional>

#include "../../optimizer/device/device_step.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"

namespace kamerton::hip::runner::detail {
namespace {

struct FixedTrainGraph final {
  float loss = 0.0F;
  backend::DeviceResidentTrainingGradients views;
};

[[nodiscard]] FixedTrainGraph
training_graph(backend::HipDeviceExecutor &executor,
               const configuration::AdmittedConfiguration &configuration,
               const engine::InitializedEngine &owner,
               std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
               const TrainStep &step,
               const backend::DeviceResidentGraphViews *parameters,
               backend::DeviceResidentTrainingWorkspace &workspace) {
  const auto input =
      read_source<float>(training_input(inputs, step.input_role), "input",
                         source_shape(configuration, "input"));
  const auto target =
      read_target(configuration, training_input(inputs, step.target_role));
  const auto identity = require_loss_identity(
      configuration, "resident train requires a selected loss");
  const auto blocks = device_blocks(owner);
  const auto request = device_loss_forward_request(owner, input.view(), blocks,
                                                   identity, target);
  return with_device_target_refusal([&] {
    auto forward = executor.graph_loss_forward(
        request, configuration.execution_configuration(), parameters,
        &workspace, nullptr, backend::GraphLossReadback::download);
    const float loss = forward.loss().values().front();
    return FixedTrainGraph{
        .loss = loss,
        .views = executor.graph_loss_backward_training(
            forward, configuration.execution_configuration(), &workspace),
    };
  });
}

[[nodiscard]] backend::DeviceResidentTrainingGradients
training_graph_cyclic(backend::HipDeviceExecutor &executor,
                      const configuration::AdmittedConfiguration &configuration,
                      const engine::InitializedEngine &owner,
                      const dtypes::TensorView<float> &input,
                      const SourceTarget &target,
                      const backend::DeviceResidentGraphViews *parameters,
                      backend::DeviceResidentTrainingWorkspace &workspace) {
  const auto identity = require_loss_identity(
      configuration, "resident train requires a selected loss");
  const auto blocks = device_blocks(owner);
  const auto request =
      device_loss_forward_request(owner, input, blocks, identity, target);
  return with_device_target_refusal([&] {
    auto forward = executor.graph_loss_forward(
        request, configuration.execution_configuration(), parameters,
        &workspace, nullptr, backend::GraphLossReadback::skip);
    return executor.graph_loss_backward_training(
        forward, configuration.execution_configuration(), &workspace);
  });
}

struct PreparedCyclicPair final {
  const TrainStep *step = nullptr;
  const ::kamerton::artifacts::ArtifactPayload *input_payload = nullptr;
  const ::kamerton::artifacts::ArtifactPayload *target_payload = nullptr;
  dtypes::OwnedTensor<float> input;
  SourceTarget target;
};

[[nodiscard]] optimizer::DeviceParameterGradientViews
ordered_views(const engine::ParameterRegistry &registry,
              const backend::DeviceResidentTrainingGradients &graph) {
  optimizer::DeviceParameterGradientViews result;
  for (const auto &entry : registry.entries()) {
    result.parameters.push_back(
        resident_view(graph.parameters, entry.descriptor()));
    result.gradients.push_back(
        resident_view(graph.gradients, entry.descriptor()));
  }
  return result;
}

/** Bind fresh optimizer views by the existing registry role mapping, never by
 * physical allocation order or a vendor-side parameter selector. */
void bind_candidate(backend::DeviceResidentGraphViews &parameters,
                    const engine::ParameterRegistry &registry,
                    const optimizer::DeviceOptimizerStepCandidate &candidate) {
  if (candidate.parameters.size() != registry.entries().size()) {
    throw std::logic_error("resident train candidate inventory differs");
  }
  for (std::size_t index = 0U; index < candidate.parameters.size(); ++index) {
    resident_view(parameters, registry.entries()[index].descriptor()) =
        candidate.parameters[index];
  }
}

} // namespace

class ResidentTrainOwner::State final {
public:
  struct FixedMode final {
    JsonValue::Array records;
    std::vector<DeviceTrainTransferRecord> transfers;
    std::optional<std::string> freeze_sha256;
    std::uint64_t completed = 0U;
  };
  struct CyclicMode final {
    std::vector<PreparedCyclicPair> pairs;
    std::string freeze_sha256;
    std::reference_wrapper<::kamerton::runner::TrainSessionCursor> cursor;
  };

  const configuration::AdmittedConfiguration &configuration;
  const engine::InitializedEngine &owner;
  const optimizer::OptimizerState &source_state;
  const optimizer::OptimizerFreezeSelection &selection;
  std::unique_ptr<backend::HipDeviceExecutor> local_executor;
  backend::HipDeviceExecutor &executor;
  optimizer::DeviceOptimizerState initial;
  optimizer::device_port::DeviceView frozen;
  engine::ParameterGenerationIdentity source_generation;
  engine::ParameterGenerationIdentity generation;
  std::optional<optimizer::DeviceOptimizerStepCandidate> candidate;
  std::optional<backend::DeviceResidentGraphViews> parameters;
  backend::DeviceResidentTrainingWorkspace workspace;
  std::variant<FixedMode, CyclicMode> mode;
  std::uint64_t predictions = 0U;
  bool failed = false;

  State(const ::kamerton::configuration::AdmittedConfiguration &admitted,
        const engine::InitializedEngine &weights,
        const optimizer::OptimizerState &optimizer_state,
        const optimizer::OptimizerFreezeSelection &freeze_selection,
        std::variant<FixedMode, CyclicMode> initial_mode,
        backend::HipDeviceExecutor *supplied_executor)
      : configuration(admitted), owner(weights), source_state(optimizer_state),
        selection(freeze_selection),
        local_executor(supplied_executor == nullptr
                           ? std::make_unique<backend::HipDeviceExecutor>()
                           : nullptr),
        executor(supplied_executor == nullptr ? *local_executor
                                              : *supplied_executor),
        initial(admit_initial()),
        frozen(optimizer::admit_freeze_selection_on_device(
            configuration.model_configuration(), selection,
            executor.optimizer_device_port())),
        source_generation(owner.parameter_registry().generation_identity()),
        generation(source_generation), mode(std::move(initial_mode)) {}

  [[nodiscard]] static CyclicMode make_cyclic_mode(
      const ::kamerton::configuration::AdmittedConfiguration &admitted,
      ResidentCyclicBinding binding) {
    const auto &cursor = binding.cursor.get();
    if (!cursor.is_cyclic() || binding.steps.size() != cursor.pair_count()) {
      throw std::logic_error("cyclic train preparation requires matching "
                             "cursor and step pairs");
    }
    const auto input_shape = source_shape(admitted, "input");
    std::vector<PreparedCyclicPair> pairs;
    pairs.reserve(binding.steps.size());
    for (const auto &step : binding.steps) {
      const auto &input_payload =
          training_input(binding.inputs, step.input_role);
      const auto &target_payload =
          training_input(binding.inputs, step.target_role);
      pairs.push_back({
          .step = &step,
          .input_payload = &input_payload,
          .target_payload = &target_payload,
          .input = read_source<float>(input_payload, "input", input_shape),
          .target = read_target(admitted, target_payload),
      });
    }
    return {
        .pairs = std::move(pairs),
        .freeze_sha256 = training_input(binding.inputs, "freeze_selection")
                             .reference()
                             .sha256(),
        .cursor = binding.cursor,
    };
  }

  [[nodiscard]] optimizer::DeviceOptimizerState admit_initial() {
    require_training_capacity(
        configuration, executor,
        engine::capacity::query_host_materialization_limit());
    return optimizer::admit_state_on_device(
        configuration, owner.parameter_registry(), source_state,
        executor.optimizer_device_port());
  }

  [[nodiscard]] engine::ParameterGenerationIdentity
  commit_step_update(backend::DeviceResidentTrainingGradients &views,
                     const optimizer::OptimizerStepContentIdentities &content);
  void step(FixedMode &fixed,
            std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
            const TrainStep &step);
  void step_cyclic(CyclicMode &cyclic, std::size_t pair_index);
};

ResidentTrainOwner::ResidentTrainOwner(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &owner,
    const optimizer::OptimizerState &state,
    const optimizer::OptimizerFreezeSelection &selection,
    backend::HipDeviceExecutor *executor)
    : state_(std::make_unique<State>(configuration, owner, state, selection,
                                     State::FixedMode(), executor)) {}

ResidentTrainOwner::ResidentTrainOwner(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &owner,
    const optimizer::OptimizerState &state,
    const optimizer::OptimizerFreezeSelection &selection,
    ResidentCyclicBinding binding, backend::HipDeviceExecutor *executor)
    : state_(std::make_unique<State>(
          configuration, owner, state, selection,
          State::make_cyclic_mode(configuration, binding), executor)) {}

ResidentTrainOwner::~ResidentTrainOwner() = default;
ResidentTrainOwner::ResidentTrainOwner(ResidentTrainOwner &&) noexcept =
    default;
ResidentTrainOwner &
ResidentTrainOwner::operator=(ResidentTrainOwner &&) noexcept = default;

engine::ParameterGenerationIdentity
ResidentTrainOwner::State::commit_step_update(
    backend::DeviceResidentTrainingGradients &views,
    const optimizer::OptimizerStepContentIdentities &content) {
  auto &port = executor.optimizer_device_port();
  const auto &current = candidate.has_value() ? candidate->state : initial;
  const auto next_generation = optimizer::device_update_generation(
      configuration, content, generation, current.update_count, selection);
  // apply_step_on_device finishes StatusBatchScope via
  // HipOptimizerDevicePort::finish_status_batch, which executes
  // hipStreamSynchronize on the executor stream before returning.
  auto next = optimizer::apply_step_on_device(
      configuration, ordered_views(owner.parameter_registry(), views), current,
      frozen, port);
  parameters = std::move(views.parameters);
  bind_candidate(*parameters, owner.parameter_registry(), next);
  candidate = std::move(next);
  return next_generation;
}

void ResidentTrainOwner::State::step(
    FixedMode &fixed,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const TrainStep &step) {
  const auto &port = executor.optimizer_device_port();
  const auto &freeze = training_input(inputs, "freeze_selection");
  const auto optimizer_before = port.transfer_ledger();
  const auto graph_before =
      backend::HipOptimizerDevicePort::thread_graph_transfer_ledger();
  const auto &input = training_input(inputs, step.input_role);
  const auto &target = training_input(inputs, step.target_role);
  auto graph = training_graph(executor, configuration, owner, inputs, step,
                              parameters.has_value() ? &*parameters : nullptr,
                              workspace);
  const auto next_generation = commit_step_update(
      graph.views, {
                       .input_sha256 = input.reference().sha256(),
                       .target_sha256 = target.reference().sha256(),
                       .freeze_selection_sha256 = freeze.reference().sha256(),
                   });
  fixed.transfers.push_back({
      .optimizer_before = optimizer_before,
      .optimizer_after = port.transfer_ledger(),
      .graph_before = graph_before,
      .graph_after =
          backend::HipOptimizerDevicePort::thread_graph_transfer_ledger(),
  });
  fixed.records.push_back(::kamerton::runner::make_train_step_record({
      .step_ordinal = step.ordinal,
      .input = input.reference(),
      .target = target.reference(),
      .loss = graph.loss,
      .incoming_generation = generation.value(),
      .outgoing_generation = next_generation.value(),
  }));
  generation = next_generation;
  ++fixed.completed;
}

void ResidentTrainOwner::run(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::span<const TrainStep> steps) {
  auto *fixed = state_ ? std::get_if<State::FixedMode>(&state_->mode) : nullptr;
  if (fixed == nullptr || state_->failed || steps.empty()) {
    throw std::logic_error("resident train requires a live owner and work");
  }
  try {
    if (state_->owner.parameter_registry().generation_identity().value() !=
        state_->source_generation.value()) {
      throw std::logic_error("resident train source generation changed");
    }
    const auto &digest =
        training_input(inputs, "freeze_selection").reference().sha256();
    if (fixed->freeze_sha256.has_value() && *fixed->freeze_sha256 != digest) {
      throw std::logic_error("resident train freeze authority changed");
    }
    fixed->freeze_sha256 = digest;
    for (const auto &step : steps) {
      state_->step(*fixed, inputs, step);
    }
  } catch (...) {
    state_->failed = true;
    throw;
  }
}

void ResidentTrainOwner::State::step_cyclic(CyclicMode &cyclic,
                                            std::size_t pair_index) {
  const auto &pair = cyclic.pairs[pair_index];
  auto views = training_graph_cyclic(
      executor, configuration, owner, pair.input.view(), pair.target,
      parameters.has_value() ? &*parameters : nullptr, workspace);
  const auto next_generation = commit_step_update(
      views, {
                 .input_sha256 = pair.input_payload->reference().sha256(),
                 .target_sha256 = pair.target_payload->reference().sha256(),
                 .freeze_selection_sha256 = cyclic.freeze_sha256,
             });
  cyclic.cursor.get().record_completed_step({
      .pair_index = pair_index,
      .incoming_generation = generation.value(),
      .outgoing_generation = next_generation.value(),
  });
  generation = next_generation;
}

void ResidentTrainOwner::run_cyclic(std::uint32_t count) {
  auto *cyclic =
      state_ ? std::get_if<State::CyclicMode>(&state_->mode) : nullptr;
  if (cyclic == nullptr || state_->failed) {
    throw std::logic_error("cyclic resident train requires prepared owner");
  }
  auto &state = *state_;
  const auto &cursor = cyclic->cursor.get();
  cursor.require_run_count(count);
  try {
    if (state.owner.parameter_registry().generation_identity().value() !=
        state.source_generation.value()) {
      throw std::logic_error("resident train source generation changed");
    }
    // Each step_cyclic completes its device forward, backward, and optimizer
    // update through commit_step_update -> hipStreamSynchronize, so all GPU
    // work for this RUN finishes on device before run_cyclic returns an ACK.
    for (std::uint32_t step_index = 0U; step_index < count; ++step_index) {
      state.step_cyclic(*cyclic, cursor.next_pair_index());
    }
  } catch (...) {
    state.failed = true;
    throw;
  }
}

DeviceTrainSequence ResidentTrainOwner::publish() {
  if (!state_ || state_->failed || !state_->candidate.has_value()) {
    throw std::logic_error("resident train requires completed live work");
  }
  auto &state = *state_;
  if (state.owner.parameter_registry().generation_identity().value() !=
      state.source_generation.value()) {
    throw std::logic_error("resident train source generation changed");
  }
  if (auto *cyclic = std::get_if<State::CyclicMode>(&state.mode);
      cyclic != nullptr) {
    const auto &cursor = cyclic->cursor.get();
    auto published = optimizer::publish_device_sequence(
        state.configuration, state.owner.parameter_registry(),
        state.source_state, *state.candidate, state.generation,
        cursor.completed(), state.executor.optimizer_device_port());
    JsonValue::Array records;
    const float final_loss =
        state.executor.download_resident_loss(state.workspace);
    records.push_back(cursor.make_final_step_record(
        final_loss,
        [&](std::size_t index) -> const TrainStep & {
          return *cyclic->pairs[index].step;
        },
        [&](std::string_view role)
            -> const ::kamerton::contracts::protocol::ArtifactReference & {
          const auto &pair = cyclic->pairs[cursor.final_pair_index()];
          return role == pair.step->input_role
                     ? pair.input_payload->reference()
                     : pair.target_payload->reference();
        }));
    return {
        .candidate = std::move(published),
        .records = std::move(records),
        .transfers = {},
    };
  }
  const auto &fixed = std::get<State::FixedMode>(state.mode);
  auto published = optimizer::publish_device_sequence(
      state.configuration, state.owner.parameter_registry(), state.source_state,
      *state.candidate, state.generation, fixed.completed,
      state.executor.optimizer_device_port());
  JsonValue::Array records;
  records.reserve(fixed.records.size());
  for (const auto &record : fixed.records) {
    records.push_back(configuration::detail::clone_json_value(record));
  }
  return {
      .candidate = std::move(published),
      .records = std::move(records),
      .transfers = fixed.transfers,
  };
}

engine::GraphOutput
ResidentTrainOwner::predict(const dtypes::TensorView<float> &input) {
  if (!state_ || state_->failed ||
      state_->owner.parameter_registry().generation_identity().value() !=
          state_->source_generation.value()) {
    throw std::logic_error("resident prediction requires a live current owner");
  }
  auto &state = *state_;
  try {
    const auto blocks = device_blocks(state.owner);
    auto computed = with_device_target_refusal([&] {
      return state.executor.graph_output_resident(
          device_graph(state.owner, input, blocks),
          state.configuration.execution_configuration(), state.parameters,
          state.workspace);
    });
    auto result =
        publish_device_compute(std::move(computed.output),
                               state.configuration.execution_configuration());
    ++state.predictions;
    return result;
  } catch (...) {
    state.failed = true;
    throw;
  }
}

std::uint64_t ResidentTrainOwner::completed_forward_count() const noexcept {
  return state_ ? state_->predictions : 0U;
}

DeviceTrainSequence execute_device_train_sequence(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    const optimizer::OptimizerState &state,
    const optimizer::OptimizerFreezeSelection &selection,
    std::span<const TrainStep> steps, backend::HipDeviceExecutor *executor) {
  ResidentTrainOwner resident(configuration, owner, state, selection, executor);
  resident.run(inputs, steps);
  return resident.publish();
}

} // namespace kamerton::hip::runner::detail
#endif
