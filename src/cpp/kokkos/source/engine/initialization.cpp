#include "engine_internal.hpp"
#include "execution_profile.hpp"
#include "kamerton/kokkos/engine/engine.hpp"

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "kamerton/determinism/stream_constants.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/random_number_generation/random_number_generation.hpp"
#include "parameter_materialization/parameter_materialization.hpp"

namespace kamerton::kokkos::engine {
namespace {

namespace shared_rng = ::kamerton::random_number_generation;

constexpr std::uint64_t normal_streams_per_matrix = 128U;

[[nodiscard]] std::optional<float>
// Rule: bugprone-easily-swappable-parameters
// Reason: PRNG KATs fix independent seed, matrix, element and rejection-
// attempt roles.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
normal_candidate(std::uint64_t seed, std::uint64_t matrix_ordinal,
                 std::uint64_t element_index, std::uint32_t attempt) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (matrix_ordinal > 300'000'001U ||
      attempt >= shared_rng::maximum_normal_attempts) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "normal sampler address is outside PRNG-001");
  }
  const std::uint64_t matrix_offset =
      matrix_ordinal * normal_streams_per_matrix;
  const std::uint64_t stream_identity =
      determinism::stream_constants::normal_base + matrix_offset +
      static_cast<std::uint64_t>(attempt / 2U);
  if (stream_identity > determinism::stream_constants::normal_maximum) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "normal sampler stream is outside PRNG-001");
  }
  return shared_rng::normal_attempt_candidate(
      element_index, shared_rng::construct_stream(stream_identity, seed),
      attempt);
}

[[nodiscard]] float indexed_normal(std::uint64_t seed,
                                   std::uint64_t matrix_ordinal,
                                   std::uint64_t element_index) {
  return shared_rng::sample_normal_window(
      [&](std::uint32_t attempt) {
        return normal_candidate(seed, matrix_ordinal, element_index, attempt);
      },
      [] {
        return EngineError(
            EngineErrorCode::normal_sampler_window_exhausted,
            "normal sampler exhausted its finite 256-attempt window");
      });
}

[[nodiscard]] std::vector<float> matrix_values(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const configuration::ParameterShapeDescriptor &descriptor,
    std::uint64_t matrix_ordinal) {
  const std::uint64_t element_count =
      descriptor.shape().checked_element_count();
  const float scale =
      detail::parameter_scale_for(model_configuration, descriptor.graph_role());
  return detail::sample_scaled_normal_values(
      {
          .extent = element_count,
          .extent_role = "parameter extent",
          .scale = scale,
          .nonfinite_message = "initialized matrix contains a nonfinite value",
      },
      [&](std::uint64_t element_index) {
        return indexed_normal(initialization.parameter_seed(), matrix_ordinal,
                              element_index);
      });
}

[[nodiscard]] std::vector<float> values_for(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const configuration::ParameterShapeDescriptor &descriptor,
    std::uint64_t &matrix_ordinal) {
  return ::kamerton::configuration::initial_parameter_values<
      EngineError, EngineErrorCode::parameter_plan_mismatch>(
      descriptor, matrix_ordinal,
      [](std::uint64_t count) {
        return detail::checked_native_extent(count, "parameter extent");
      },
      [&](const configuration::ParameterShapeDescriptor &matrix_descriptor,
          std::uint64_t ordinal) {
        return matrix_values(model_configuration, initialization,
                             matrix_descriptor, ordinal);
      });
}

[[nodiscard]] ParameterRegistry initialize_registry(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization) {
  if (!Kokkos::is_initialized()) {
    throw backend::DeviceError(
        backend::DeviceErrorCode::kokkos_not_initialized,
        "Kokkos must be initialized before engine initialization");
  }
  if (!determinism::strict_scalar_semantics_supported()) {
    throw EngineError(
        EngineErrorCode::strict_scalar_semantics_unsupported,
        "host failed the frozen strict scalar semantics witness battery");
  }
  const configuration::ParameterShapePlan plan =
      configuration::plan_parameter_shapes(model_configuration);
  std::vector<detail::HostParameter> parameters;
  parameters.reserve(
      detail::checked_native_extent(plan.size(), "parameter extent"));
  std::uint64_t matrix_ordinal = 0U;
  for (const configuration::ParameterShapeDescriptor descriptor : plan) {
    parameters.push_back(detail::HostParameter{
        .descriptor = descriptor,
        .values = values_for(model_configuration, initialization, descriptor,
                             matrix_ordinal),
    });
  }
  ParameterGenerationIdentity generation =
      detail::fingerprint_host_parameters(parameters);
  return detail::materialize_parameter_registry(std::move(parameters),
                                                std::move(generation));
}

} // namespace

InitializedEngine::InitializedEngine(
    ParameterRegistry parameter_registry,
    const configuration::AdmittedConfiguration &configuration,
    std::optional<configuration::AuthenticatedInitializationInput>
        initialization)
    : parameter_registry_(std::move(parameter_registry)),
      model_configuration_(configuration.model_configuration()),
      execution_configuration_(configuration.execution_configuration()),
      workload_configuration_(configuration.workload_configuration()),
      optimizer_configured_(
          configuration.optimizer_configuration().has_value()),
      initialization_input_(std::move(initialization)) {}

InitializedEngine initialize(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization) {
  detail::require_graph_execution(configuration.execution_configuration());
  try {
    return detail::engine_allocation_boundary(
        "Kokkos engine initialization", [&] {
          return InitializedEngine(
              initialize_registry(configuration.model_configuration(),
                                  initialization),
              configuration, initialization);
        });
  } catch (const EngineError &) {
    throw;
  } catch (const backend::DeviceError &) {
    throw;
  } catch (const determinism::StrictScalarMathError &error) {
    throw EngineError(EngineErrorCode::strict_scalar_semantics_unsupported,
                      error.what());
  }
}

const configuration::WorkloadConfiguration &
InitializedEngine::workload_configuration() const & {
  if (!workload_configuration_.has_value()) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "graph operation requires workload_configuration");
  }
  return *workload_configuration_;
}

const configuration::AuthenticatedInitializationInput &
InitializedEngine::initialization_input() const & {
  if (!initialization_input_.has_value()) {
    throw EngineError(
        EngineErrorCode::graph_operation_refused,
        "operation requires authenticated initialization lineage");
  }
  return *initialization_input_;
}

backend::DeviceProductWorkspace &InitializedEngine::product_workspace() {
  if (!product_workspace_.has_value()) {
    product_workspace_.emplace(backend::DeviceProductWorkspace::for_model(
        model_configuration_,
        static_cast<std::uint64_t>(workload_configuration().batch_size())));
  }
  return *product_workspace_;
}

} // namespace kamerton::kokkos::engine
