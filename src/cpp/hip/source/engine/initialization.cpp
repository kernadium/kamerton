#include "kamerton/hip/engine/engine.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "engine_internal.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/determinism/stream_constants.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/hip/engine/neuron_reset.hpp"
#include "kamerton/hip/random_number_generation/neuron_reset_address.hpp"
#include "kamerton/random_number_generation/random_number_generation.hpp"

namespace kamerton::hip::engine {
namespace {

namespace shared_rng = ::kamerton::random_number_generation;

constexpr std::uint64_t normal_streams_per_matrix = 128U;
using shared_rng::maximum_normal_attempts;

[[gnu::noinline]] float multiply_binary32(float left, float right) {
  return left * right;
}

/** One element of one initialized random matrix: its PRNG-001 random-matrix
 * ordinal and its row-major element index (the Philox block counter). */
struct NormalElement final {
  std::uint64_t matrix_ordinal;
  std::uint64_t element_index;
};

[[nodiscard]] std::optional<float>
normal_candidate(std::uint64_t seed, const NormalElement &element,
                 std::uint32_t attempt) {
  if (element.matrix_ordinal > 300'000'001U ||
      attempt >= maximum_normal_attempts) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "normal sampler address is outside PRNG-001");
  }
  const std::uint64_t matrix_offset =
      element.matrix_ordinal * normal_streams_per_matrix;
  const std::uint64_t stream_id = determinism::stream_constants::normal_base +
                                  matrix_offset +
                                  static_cast<std::uint64_t>(attempt / 2U);
  if (stream_id > determinism::stream_constants::normal_maximum) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "normal sampler stream is outside PRNG-001");
  }
  return shared_rng::normal_attempt_candidate(
      element.element_index, shared_rng::construct_stream(stream_id, seed),
      attempt);
}

/** PRNG-001 normal_conversion: the finite Marsaglia polar window over the
 * Philox words each sampler attempt addresses. Initialization and explicit
 * neuron reset differ only in those addresses. */
template <typename AttemptCandidate>
[[nodiscard]] float windowed_normal(const AttemptCandidate &attempt_candidate) {
  return shared_rng::sample_normal_window(attempt_candidate, [] {
    return EngineError(
        EngineErrorCode::normal_sampler_window_exhausted,
        "normal sampler exhausted its finite 256-attempt window");
  });
}

[[nodiscard]] float indexed_normal(std::uint64_t seed,
                                   const NormalElement &element) {
  return windowed_normal([&](std::uint32_t attempt) {
    return normal_candidate(seed, element, attempt);
  });
}

[[nodiscard]] float
scale_for(const configuration::ModelConfiguration &model_configuration,
          configuration::GraphParameterRole role) {
  return ::kamerton::configuration::matrix_parameter_scale<
      EngineError, EngineErrorCode::parameter_plan_mismatch>(
      model_configuration, role, determinism::inverse_square_root,
      determinism::multiply_positive_normal);
}

[[nodiscard]] std::size_t native_extent(std::uint64_t element_count) {
  return configuration::checked_native_extent(
      element_count, "parameter extent", [](const std::string &message) {
        return EngineError(EngineErrorCode::extent_unrepresentable, message);
      });
}

[[nodiscard]] std::vector<float> matrix_values(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const configuration::ParameterShapeDescriptor &descriptor,
    std::uint64_t matrix_ordinal) {
  const std::size_t element_count =
      native_extent(descriptor.shape().checked_element_count());
  std::vector<float> values;
  values.reserve(element_count);
  const float scale = scale_for(model_configuration, descriptor.graph_role());
  for (std::uint64_t element_index = 0U;
       element_index < descriptor.shape().checked_element_count();
       ++element_index) {
    const float value =
        multiply_binary32(indexed_normal(initialization.parameter_seed(),
                                         {
                                             .matrix_ordinal = matrix_ordinal,
                                             .element_index = element_index,
                                         }),
                          scale);
    if (!std::isfinite(value)) {
      throw EngineError(EngineErrorCode::nonfinite_parameter,
                        "initialized matrix contains a nonfinite value");
    }
    values.push_back(value);
  }
  return values;
}

[[nodiscard]] std::vector<float> values_for(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const configuration::ParameterShapeDescriptor &descriptor,
    std::uint64_t &matrix_ordinal) {
  return ::kamerton::configuration::initial_parameter_values<
      EngineError, EngineErrorCode::parameter_plan_mismatch>(
      descriptor, matrix_ordinal, native_extent,
      [&](const configuration::ParameterShapeDescriptor &matrix_descriptor,
          std::uint64_t ordinal) {
        return matrix_values(model_configuration, initialization,
                             matrix_descriptor, ordinal);
      });
}

/** The authenticated key, generation and intermediate row/column shared by
 * the three slices of one reset coordinate. */
struct NeuronResetCoordinate final {
  std::uint64_t parameter_seed;
  std::uint32_t neuron_reset_generation;
  std::uint64_t intermediate_index;
};

/** One owning block matrix: its PRNG-001 random-matrix ordinal, its GRAPH-001
 * role (which selects the scale) and whether the selected slice is
 * a column (down projection) rather than a row (up and gate projections). */
struct NeuronResetMatrix final {
  std::uint64_t random_matrix_ordinal;
  configuration::GraphParameterRole role;
  bool column;
};

/** The model_width selected elements of one matrix in model-index order. */
[[nodiscard]] std::vector<float>
neuron_reset_slice(const configuration::ModelConfiguration &model,
                   const NeuronResetCoordinate &coordinate,
                   const NeuronResetMatrix &matrix) {
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model.intermediate_width());
  const float scale = scale_for(model, matrix.role);
  std::vector<float> values;
  values.reserve(native_extent(model_width));
  for (std::uint64_t model_index = 0U; model_index < model_width;
       ++model_index) {
    // GRAPH-001 row-major element index inside the complete owning matrix:
    // [intermediate_width, model_width] for up and gate, [model_width,
    // intermediate_width] for down.
    const std::uint64_t element_index =
        matrix.column
            ? (model_index * intermediate_width) + coordinate.intermediate_index
            : (coordinate.intermediate_index * model_width) + model_index;
    const float normal = windowed_normal([&](std::uint32_t attempt) {
      const auto address = random_number_generation::neuron_reset_address(
          {
              .random_matrix_ordinal = matrix.random_matrix_ordinal,
              .neuron_reset_generation = coordinate.neuron_reset_generation,
              .element_index = element_index,
          },
          attempt);
      return shared_rng::normal_attempt_candidate(
          address.block_counter,
          shared_rng::construct_stream(address.stream_id,
                                       coordinate.parameter_seed),
          attempt);
    });
    // round32(normal * effective_scale), the specified order.
    const float value = multiply_binary32(normal, scale);
    if (!std::isfinite(value)) {
      throw EngineError(EngineErrorCode::nonfinite_parameter,
                        "neuron reset material contains a nonfinite value");
    }
    values.push_back(value);
  }
  return values;
}

[[nodiscard]] NeuronResetWeights
checked_neuron_reset_weights(const configuration::ModelConfiguration &model,
                             const NeuronResetCoordinate &coordinate,
                             std::uint64_t block_number) {
  using enum configuration::GraphParameterRole;
  // contract (PRNG-001 explicit_neuron_reset.address.matrix_role_ordinals):
  // up = 1 + 3b, gate = 2 + 3b, down = 3 + 3b.
  const std::uint64_t up_ordinal = 1U + (3U * block_number);
  const auto model_width = static_cast<std::uint64_t>(model.model_width());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model.intermediate_width());
  // Refuse before any destination is allocated: the down matrix's last
  // element at the last attempt is the largest address of this coordinate.
  static_cast<void>(random_number_generation::neuron_reset_address(
      {
          .random_matrix_ordinal = up_ordinal + 2U,
          .neuron_reset_generation = coordinate.neuron_reset_generation,
          .element_index = (model_width * intermediate_width) - 1U,
      },
      maximum_normal_attempts - 1U));
  return {
      .up_projection_row =
          neuron_reset_slice(model, coordinate,
                             {
                                 .random_matrix_ordinal = up_ordinal,
                                 .role = block_up_projection_weight,
                                 .column = false,
                             }),
      .gate_projection_row =
          neuron_reset_slice(model, coordinate,
                             {
                                 .random_matrix_ordinal = up_ordinal + 1U,
                                 .role = block_gate_projection_weight,
                                 .column = false,
                             }),
      .down_projection_column =
          neuron_reset_slice(model, coordinate,
                             {
                                 .random_matrix_ordinal = up_ordinal + 2U,
                                 .role = block_down_projection_weight,
                                 .column = true,
                             }),
  };
}

void require_strict_scalar_semantics() {
  if (!determinism::strict_scalar_semantics_supported()) {
    throw EngineError(
        EngineErrorCode::strict_scalar_semantics_unsupported,
        "host failed the frozen strict scalar semantics witness battery");
  }
}

} // namespace

NeuronResetWeights materialize_neuron_reset_weights(
    const configuration::ModelConfiguration &model_configuration,
    std::uint64_t parameter_seed, std::uint64_t block_number,
    std::uint64_t intermediate_index, std::uint32_t neuron_reset_generation) {
  require_strict_scalar_semantics();
  if (std::cmp_greater_equal(block_number, model_configuration.block_count()) ||
      std::cmp_greater_equal(intermediate_index,
                             model_configuration.intermediate_width())) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "neuron reset coordinate is outside GRAPH-001");
  }
  try {
    return checked_neuron_reset_weights(
        model_configuration,
        {
            .parameter_seed = parameter_seed,
            .neuron_reset_generation = neuron_reset_generation,
            .intermediate_index = intermediate_index,
        },
        block_number);
  } catch (const random_number_generation::NeuronResetAddressError &error) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch, error.what());
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "neuron reset material allocation failed");
  } catch (const determinism::StrictScalarMathError &error) {
    throw EngineError(EngineErrorCode::strict_scalar_semantics_unsupported,
                      error.what());
  }
}

namespace detail {

ParameterRegistry initialize_parameter_registry(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const std::optional<capacity::MaterializationLimit> &limit) {
  capacity::require_parameter_materialization(model_configuration, limit);
  require_strict_scalar_semantics();
  try {
    const configuration::ParameterShapePlan plan =
        configuration::plan_parameter_shapes(model_configuration);
    const std::size_t parameter_count = native_extent(plan.size());
    std::vector<ParameterRegistryEntry> entries;
    entries.reserve(parameter_count);
    std::uint64_t matrix_ordinal = 0U;
    for (const configuration::ParameterShapeDescriptor descriptor : plan) {
      entries.push_back(ParameterRegistryBuilder::entry(
          descriptor, values_for(model_configuration, initialization,
                                 descriptor, matrix_ordinal)));
    }
    return ParameterRegistryBuilder::registry(std::move(entries));
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "parameter registry allocation failed");
  } catch (const std::length_error &) {
    throw EngineError(EngineErrorCode::extent_unrepresentable,
                      "parameter registry extent is unrepresentable");
  } catch (const determinism::StrictScalarMathError &error) {
    throw EngineError(EngineErrorCode::strict_scalar_semantics_unsupported,
                      error.what());
  }
}

} // namespace detail

InitializedEngine::InitializedEngine(
    ParameterRegistry parameter_registry,
    configuration::ModelConfiguration model_configuration,
    std::optional<configuration::WorkloadConfiguration> workload_configuration,
    configuration::ExecutionConfiguration execution_configuration)
    : parameter_registry_(std::move(parameter_registry)),
      model_configuration_(model_configuration),
      workload_configuration_(workload_configuration),
      execution_configuration_(std::move(execution_configuration)) {}

InitializedEngine initialize(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization) {
  try {
    return InitializedEngine(detail::initialize_parameter_registry(
                                 configuration.model_configuration(),
                                 initialization,
                                 capacity::query_host_materialization_limit()),
                             configuration.model_configuration(),
                             configuration.workload_configuration(),
                             configuration.execution_configuration());
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "initialized engine allocation failed");
  }
}

InitializedEngine &
InitializedEngine::operator=(InitializedEngine &&other) noexcept {
  if (this != &other) {
    // Moving a different generation into this object invalidates owners of
    // its old contents without borrowing this object's address or wrapping a
    // counter.
    if (parameter_revision_) {
      parameter_revision_->retired = true;
    }
    parameter_registry_ = std::move(other.parameter_registry_);
    parameter_revision_ = std::move(other.parameter_revision_);
    model_configuration_ = other.model_configuration_;
    workload_configuration_ = other.workload_configuration_;
    execution_configuration_ = std::move(other.execution_configuration_);
  }
  return *this;
}

const configuration::WorkloadConfiguration &
InitializedEngine::workload_configuration() const & {
  if (!workload_configuration_.has_value()) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "graph operation requires workload_configuration");
  }
  return *workload_configuration_;
}

} // namespace kamerton::hip::engine
