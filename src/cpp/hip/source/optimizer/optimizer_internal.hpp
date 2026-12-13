#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "device/device_port.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/optimizer.hpp"

namespace kamerton::hip::optimizer::detail {

struct LogicalParameterMoments final {
  std::vector<float> first_moment;
  std::vector<float> second_moment;
};

class OptimizerStateAccess final {
public:
  [[nodiscard]] static Q8MomentStorage q8(std::vector<std::uint8_t> moment_code,
                                          std::vector<float> moment_scale,
                                          configuration::TensorShape shape);
  [[nodiscard]] static OptimizerParameterState
  parameter(std::string canonical_name, OptimizerMomentStorage first_moment,
            OptimizerMomentStorage second_moment);
  [[nodiscard]] static UpdateCohortAgeState
  ages(std::vector<float> first_beta_product,
       std::vector<float> second_beta_product, std::uint64_t update_count);
  [[nodiscard]] static OptimizerState
  state(configuration::OptimizerVariant optimizer_variant,
        std::vector<OptimizerParameterState> parameter_states,
        UpdateCohortAgeState cohort_ages,
        engine::ParameterGenerationIdentity parameter_generation_identity,
        std::string configuration_sha256,
        configuration::OptimizerStateCompatibility compatibility);
  /** Bind a newly produced state to its exact parameter generation and config.
   * Transition-specific validation and publication remain with the caller. */
  [[nodiscard]] static OptimizerState
  bound_state(const configuration::AdmittedConfiguration &configuration,
              const engine::ParameterRegistry &parameters,
              configuration::OptimizerVariant optimizer_variant,
              std::vector<OptimizerParameterState> parameter_states,
              UpdateCohortAgeState cohort_ages);
  [[nodiscard]] static OptimizerStepCandidate
  step(engine::ParameterRegistry parameters, OptimizerState state);

  [[nodiscard]] static OptimizerState
  adopt_generation(OptimizerState state,
                   engine::ParameterGenerationIdentity generation);
};

[[nodiscard]] engine::ParameterGenerationIdentity derive_update_generation(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    const OptimizerFreezeSelection &selection);

[[nodiscard]] engine::ParameterGenerationIdentity derive_update_generation(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterGenerationIdentity &source_generation,
    std::uint64_t source_update_count,
    const OptimizerFreezeSelection &selection);

[[nodiscard]] std::size_t native_extent(std::uint64_t extent);
[[nodiscard]] std::size_t
cohort_count(const configuration::ModelConfiguration &model_configuration);
[[nodiscard]] device_port::CohortLayout
cohort_layout(const configuration::ModelConfiguration &model_configuration,
              const configuration::ParameterShapeDescriptor &descriptor);
[[nodiscard]] std::size_t
cohort_ordinal(const configuration::ModelConfiguration &model_configuration,
               const configuration::ParameterShapeDescriptor &descriptor,
               std::uint64_t flat_index);
using ::kamerton::optimizer::representation::q8_block_count;
using ::kamerton::optimizer::representation::q8_eligible;
[[nodiscard]] std::vector<std::uint8_t>
frozen_cohort_mask(std::size_t cohorts,
                   const OptimizerFreezeSelection &selection);
void require_incrementable_update_count(std::uint64_t update_count);
[[nodiscard]] std::string block_prefix(std::uint32_t block_number);
[[nodiscard]] bool lowercase_sha256(std::string_view value) noexcept;
[[nodiscard]] std::string slice_sha256(std::string_view parameter_name,
                                       std::span<const float> values);

[[nodiscard]] Q8MomentStorage
encode_q8(OptimizerMomentKind kind, std::span<const float> logical_moment,
          const configuration::TensorShape &shape);
[[nodiscard]] std::vector<float> decode_q8(OptimizerMomentKind kind,
                                           const Q8MomentStorage &storage);
void authenticate_q8_codebooks();
[[nodiscard]] const std::array<float, 256U> &
q8_codebook(OptimizerMomentKind kind);
[[nodiscard]] std::uint8_t
nearest_code(float value, const std::array<float, 256U> &codebook);

[[nodiscard]] std::vector<LogicalParameterMoments> validate_state(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state);
void validate_registry(
    const configuration::ModelConfiguration &model_configuration,
    const engine::ParameterRegistry &parameter_registry);
void validate_compatibility(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerState &state);
void require_compatible_configuration(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::OptimizerStateCompatibility &recorded);
[[nodiscard]] const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration);

template <typename Operation>
[[nodiscard]] decltype(auto)
run_allocation_guarded(std::string_view operation_name, Operation &&operation) {
  try {
    return std::forward<Operation>(operation)();
  } catch (const OptimizerError &) {
    throw;
  } catch (const std::bad_alloc &) {
    throw OptimizerError(OptimizerErrorCode::allocation_failed,
                         std::string(operation_name) + " allocation failed");
  } catch (const std::length_error &) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         std::string(operation_name) +
                             " extent is unrepresentable");
  }
}

[[nodiscard]] OptimizerMomentStorage
store_moment(OptimizerMomentKind kind, const OptimizerMomentStorage &previous,
             std::span<const float> logical_moment,
             const configuration::TensorShape &shape,
             std::span<const std::uint8_t> changed_elements);
[[nodiscard]] engine::ParameterRegistry
build_parameter_registry(const engine::ParameterRegistry &source,
                         std::vector<std::vector<float>> values);

[[nodiscard]] float multiply_binary32(float left, float right);
[[nodiscard]] float divide_binary32(float numerator, float denominator);
void require_finite(float value, std::string_view role);

} // namespace kamerton::hip::optimizer::detail
