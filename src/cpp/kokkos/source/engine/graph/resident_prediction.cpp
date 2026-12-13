#include "kamerton/kokkos/engine/resident_prediction.hpp"

#include <limits>
#include <tuple>
#include <variant>

#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../../backend/projection_execution.hpp"
#include "../compute/compute_tensor.hpp"
#include "../execution_profile.hpp"
#include "../input_projection/input_projection_forward.hpp"
#include "../runner_access/runner_access.hpp"
#include "graph_error_boundary.hpp"
#include "graph_evaluation.hpp"
#include "graph_output_projection.hpp"
#include "resident_prediction_access.hpp"

namespace kamerton::kokkos::engine {
namespace {

struct PredictionStorage final {
  std::variant<backend::DeviceFloatStorage, backend::DeviceBFloat16Storage>
      values;
  ::kamerton::configuration::TensorShape shape;
};

template <backend::DeviceComputeElement Element>
PredictionStorage
predict_graph(const configuration::ModelConfiguration &model,
              const detail::ComputeParameterRegistry<Element> &parameters,
              const backend::DeviceTensorView &input,
              backend::DeviceProductWorkspace &workspace,
              backend::detail::ProjectionExecutionWitness &witness) {
  const backend::detail::ScopedSessionStoragePool storage_pool(workspace);
  backend::detail::ScopedDeferredStatusPhase deferred_phase(
      "kamerton_kokkos_predict_graph_status");
  const auto converted = detail::compute_storage<Element>(input);
  const auto compute_input = detail::compute_view(input, converted);
  witness.expect_input(compute_input.descriptor().storage_identity());
  // GRAPH-001: h0 = Q(input * W_in^T); public operations own the logical Q
  // stores.
  const auto projection = detail::input_projection_forward(
      compute_input, parameters.get("input_projection.weight").view(),
      workspace);
  backend::DeviceStorage<Element> stream;
  const auto normalization = detail::evaluate_final_rms_normalization(
      model, parameters,
      detail::canonical_view(projection.result(), projection.shape()),
      workspace, [&](std::size_t, const auto &, auto operations) {
        const auto &result = operations.residual_result();
        // Retain the next stream, not graph-wide reverse authority.
        stream = result.next_residual_stream();
        return detail::canonical_view(stream,
                                      result.next_residual_stream_shape());
      });
  // GRAPH-001: output = Q(RMSNorm(h_last) * W_out^T [+ bias]).
  const auto output = detail::evaluate_output_projection(
      model, parameters, normalization, workspace);
  deferred_phase.complete_and_validate(
      {
          .launch_error_context = "Kokkos resident prediction completion",
          .completion_fence_label =
              model.output_bias() ? "Kamerton ordinary dense-forward completion"
                                  : "Kamerton library-product store completion",
      },
      "execution Kokkos graph forward");
  return {
      .values = detail::output_storage(output),
      .shape = detail::output_shape(output),
  };
}

void require_context(int device_ordinal) {
  if (!Kokkos::is_initialized()) {
    throw backend::DeviceError(
        backend::DeviceErrorCode::kokkos_not_initialized,
        "resident prediction requires initialized Kokkos");
  }
  if (backend::detail::execution_device_ordinal(
          backend::DeviceExecutionSpace{}) != device_ordinal) {
    throw EngineError(EngineErrorCode::unsupported_execution_profile,
                      "resident prediction requires its loaded Kokkos context");
  }
}

auto execution_identity(
    const configuration::ExecutionConfiguration &execution) {
  return std::tuple(
      execution.target().engine_id, execution.target().backend_id,
      execution.target().provider_id, execution.target().configuration_id,
      execution.target().target_id, execution.target().device_id,
      execution.data_types().master, execution.data_types().compute,
      execution.data_types().accumulation, execution.data_types().storage,
      execution.materialization_permission());
}

} // namespace

class PredictionResult::Implementation final {
public:
  explicit Implementation(PredictionStorage output_value)
      : output(std::move(output_value)) {}
  PredictionStorage output;
};

PredictionResult::PredictionResult(
    std::unique_ptr<Implementation> implementation)
    : implementation_(std::move(implementation)) {}
PredictionResult::~PredictionResult() = default;
PredictionResult::PredictionResult(PredictionResult &&) noexcept = default;
PredictionResult &
PredictionResult::operator=(PredictionResult &&) noexcept = default;

GraphOutputView PredictionResult::output() const & {
  if (!implementation_) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "prediction result has been moved");
  }
  return std::visit(
      [&](const auto &storage) -> GraphOutputView {
        return detail::canonical_view(storage, implementation_->output.shape);
      },
      implementation_->output.values);
}

class ResidentPredictionOwner::Implementation final {
public:
  explicit Implementation(const InitializedEngine &source)
      : model(source.model_configuration()),
        workload(source.workload_configuration()),
        execution(source.execution_configuration()),
        device_ordinal(backend::detail::execution_device_ordinal(
            backend::DeviceExecutionSpace{})),
        revision(source.parameter_registry().revision_),
        parameters(
            execution.data_types().compute ==
                    configuration::NumericDataType::bf16
                ? Parameters(
                      detail::ComputeParameterRegistry<backend::DeviceBFloat16>(
                          source.parameter_registry()))
                : Parameters(detail::ComputeParameterRegistry<float>(
                      source.parameter_registry()))),
        product_workspace(backend::DeviceProductWorkspace::for_forward(
            model, static_cast<std::uint64_t>(workload.batch_size()))) {}

  void require_current(const backend::DeviceTensorView &input) const {
    require_context(device_ordinal);
    if (!revision || !revision->current) {
      throw EngineError(
          EngineErrorCode::parameter_generation_mismatch,
          "resident generation is stale; explicit adopt_weights is required");
    }
    detail::require_graph_input(model, workload, input);
  }

  using Parameters =
      std::variant<detail::ComputeParameterRegistry<float>,
                   detail::ComputeParameterRegistry<backend::DeviceBFloat16>>;
  configuration::ModelConfiguration model;
  configuration::WorkloadConfiguration workload;
  configuration::ExecutionConfiguration execution;
  int device_ordinal;
  std::shared_ptr<const ParameterRegistry::ParameterRevision> revision;
  Parameters parameters;
  backend::DeviceProductWorkspace product_workspace;
  std::optional<PredictionStorage> injected_cached_return;
  std::uint64_t completed = 0U;
};

ResidentPredictionOwner::ResidentPredictionOwner(
    const InitializedEngine &weights, const backend::DeviceTensorView &example)
    : ResidentPredictionOwner(weights, example, false) {}

ResidentPredictionOwner::ResidentPredictionOwner(
    const InitializedEngine &weights, const backend::DeviceTensorView &example,
    bool training_owner) {
  implementation_ = detail::graph_error_boundary([&] {
    if (!Kokkos::is_initialized()) {
      throw backend::DeviceError(
          backend::DeviceErrorCode::kokkos_not_initialized,
          "resident prediction requires initialized Kokkos");
    }
    detail::require_graph_execution(weights.execution_configuration());
    if (!training_owner &&
        (weights.optimizer_configured_ ||
         weights.workload_configuration().loss_identity().has_value())) {
      throw EngineError(EngineErrorCode::graph_operation_refused,
                        "resident prediction requires a weights-only workload");
    }
    if (!weights.parameter_registry().revision_) {
      throw EngineError(EngineErrorCode::parameter_generation_mismatch,
                        "resident prediction refuses moved-from weights");
    }
    detail::require_graph_input(weights.model_configuration(),
                                weights.workload_configuration(), example);
    return std::make_unique<Implementation>(weights);
  });
}

ResidentPredictionOwner detail::RunnerEngineAccess::prepare_training_prediction(
    const InitializedEngine &source, const backend::DeviceTensorView &input) {
  return ResidentPredictionOwner(source, input, true);
}

ResidentPredictionOwner::~ResidentPredictionOwner() = default;
ResidentPredictionOwner::ResidentPredictionOwner(
    ResidentPredictionOwner &&) noexcept = default;
ResidentPredictionOwner &ResidentPredictionOwner::operator=(
    ResidentPredictionOwner &&) noexcept = default;

void ResidentPredictionOwner::adopt_weights(
    const InitializedEngine &weights,
    const backend::DeviceTensorView &example) {
  if (implementation_) {
    require_context(implementation_->device_ordinal);
  }
  if (implementation_ &&
      (implementation_->model != weights.model_configuration() ||
       implementation_->workload.batch_size() !=
           weights.workload_configuration().batch_size() ||
       implementation_->workload.loss_identity() !=
           weights.workload_configuration().loss_identity() ||
       execution_identity(implementation_->execution) !=
           execution_identity(weights.execution_configuration()))) {
    throw EngineError(
        EngineErrorCode::state_configuration_mismatch,
        "adoption requires the same model, workload and execution");
  }
  ResidentPredictionOwner candidate(weights, example);
  implementation_.swap(candidate.implementation_);
}

PredictionResult
ResidentPredictionOwner::predict(const backend::DeviceTensorView &input) {
  return detail::graph_error_boundary([&] {
    if (!implementation_ || implementation_->completed ==
                                std::numeric_limits<std::uint64_t>::max()) {
      throw EngineError(EngineErrorCode::graph_operation_refused,
                        "resident prediction owner is moved or exhausted");
    }
    implementation_->require_current(input);
    backend::detail::ProjectionExecutionWitness witness;
    auto result = [&] {
      if (implementation_->injected_cached_return) {
        auto cached = std::move(*implementation_->injected_cached_return);
        implementation_->injected_cached_return.reset();
        return cached;
      }
      return std::visit(
          [&](const auto &parameters) {
            return predict_graph(implementation_->model, parameters, input,
                                 implementation_->product_workspace, witness);
          },
          implementation_->parameters);
    }();
    witness.require_complete(
        static_cast<std::uint64_t>(implementation_->model.block_count()));
    PredictionResult prediction(
        std::make_unique<PredictionResult::Implementation>(std::move(result)));
    // Existing compound operations fence and read ordinary status inside this
    // call; the low-level witness is checked before completion advances.
    ++implementation_->completed;
    return prediction;
  });
}

std::uint64_t
ResidentPredictionOwner::completed_forward_count() const noexcept {
  return implementation_ ? implementation_->completed : 0U;
}

void ResidentPredictionOwner::observe_resident_forward_sequence(
    std::span<const backend::DeviceTensorView> inputs) {
  if (inputs.size() != 2U || inputs[0].descriptor().storage_identity() ==
                                 inputs[1].descriptor().storage_identity()) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "resident probe requires two distinct input identities");
  }
  for (std::size_t cycle = 0U; cycle < 2U; ++cycle) {
    const auto first = predict(inputs[0]);
    const auto second = predict(inputs[1]);
    if (detail::ResidentPredictionAccess::owned_output_identity(first) ==
        detail::ResidentPredictionAccess::owned_output_identity(second)) {
      throw EngineError(EngineErrorCode::runtime_failure,
                        "resident predictions reused one live output identity");
    }
  }
}

void detail::ResidentPredictionAccess::inject_cached_return_once(
    ResidentPredictionOwner &owner, const PredictionResult &cached) {
  if (!owner.implementation_ || !cached.implementation_) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "cache control requires live owners");
  }
  owner.implementation_->injected_cached_return =
      cached.implementation_->output;
}

contracts::StorageIdentity
detail::ResidentPredictionAccess::owned_output_identity(
    const PredictionResult &result) {
  if (!result.implementation_) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "prediction result has been moved");
  }
  return std::visit(
      [](const auto &storage) {
        return contracts::StorageIdentity::for_owner(storage);
      },
      result.implementation_->output.values);
}

const void *detail::ResidentPredictionAccess::compute_weight_data(
    const ResidentPredictionOwner &owner, std::string_view name) {
  return std::visit(
      [&](const auto &parameters) -> const void * {
        return parameters.get(name).view().storage().data();
      },
      owner.implementation_->parameters);
}

} // namespace kamerton::kokkos::engine
