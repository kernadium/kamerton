#include "kamerton/kokkos/optimizer/step.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"
#include "optimizer_internal.hpp"

namespace kamerton::kokkos::optimizer {
namespace {

// Host-owned semantic freshness. This transcript never reads parameter,
// gradient, or optimizer-state payloads; exact content hashing remains an
// explicit engine/optimizer checkpoint operation.
constexpr std::string_view post_apply_generation_domain =
    "kamerton:cpp_kokkos:optimizer-apply-generation:v1";

void append_model_configuration(
    cryptography::Sha256 &digest,
    const configuration::ModelConfiguration &model) {
  detail::append_u32(digest, static_cast<std::uint32_t>(model.input_width()));
  detail::append_u32(digest, static_cast<std::uint32_t>(model.model_width()));
  detail::append_u32(digest,
                     static_cast<std::uint32_t>(model.intermediate_width()));
  detail::append_u32(digest, static_cast<std::uint32_t>(model.block_count()));
  detail::append_u32(digest, static_cast<std::uint32_t>(model.output_width()));
  detail::append_u32(digest, model.output_bias() ? 1U : 0U);
  detail::append_u64(digest, std::bit_cast<std::uint64_t>(model.rms_epsilon()));
}

void append_optimizer_configuration(
    cryptography::Sha256 &digest,
    const configuration::OptimizerConfiguration &optimizer) {
  detail::append_text(digest,
                      configuration::identifier(optimizer.optimizer_variant()));
  detail::append_u32(digest,
                     std::bit_cast<std::uint32_t>(optimizer.learning_rate()));
  detail::append_u32(digest,
                     std::bit_cast<std::uint32_t>(optimizer.beta_one()));
  detail::append_u32(digest,
                     std::bit_cast<std::uint32_t>(optimizer.beta_two()));
  detail::append_u32(
      digest, std::bit_cast<std::uint32_t>(optimizer.optimizer_epsilon()));
  detail::append_u32(digest,
                     std::bit_cast<std::uint32_t>(optimizer.weight_decay()));
}

[[nodiscard]] engine::ParameterGenerationIdentity derive_generation(
    const configuration::ModelConfiguration &model,
    const configuration::OptimizerConfiguration &optimizer,
    const engine::ParameterRegistry &parameters,
    const engine::GradientRegistry &gradients, const OptimizerState &state,
    const OptimizerFreezeSelection &selection, std::uint64_t update_count,
    const OptimizerTransactionIdentity &transaction_identity) {
  cryptography::Sha256 digest;
  detail::append_text(digest, post_apply_generation_domain);
  detail::append_text(digest, transaction_identity.value());
  detail::append_text(digest, parameters.generation_identity().value());
  detail::append_text(digest,
                      gradients.source_parameter_generation_identity().value());
  detail::append_text(
      digest, engine::detail::GradientRegistryAuthorityAccess::batch_identity(
                  gradients));
  detail::append_text(digest, state.parameter_generation_identity().value());
  append_model_configuration(digest, model);
  append_optimizer_configuration(digest, optimizer);
  detail::append_u64(digest, static_cast<std::uint64_t>(
                                 selection.update_cohort_ordinals().size()));
  for (const std::uint64_t ordinal : selection.update_cohort_ordinals()) {
    detail::append_u64(digest, ordinal);
  }
  detail::append_u64(digest, update_count);
  return engine::ParameterGenerationIdentity(digest.finalize_hex());
}

struct ApplyParameterPrograms final {
  std::vector<detail::Adamw32ParameterProgramInput> fp32;
  std::vector<detail::HybridQ8ParameterProgramInput> q8;
};

[[nodiscard]] ApplyParameterPrograms
build_apply_programs(const configuration::ModelConfiguration &model,
                     const engine::ParameterRegistry &parameters,
                     const engine::GradientRegistry &gradients,
                     const OptimizerState &state) {
  ApplyParameterPrograms programs;
  auto &program_parameters = programs.fp32;
  auto &q8_program_parameters = programs.q8;
  program_parameters.reserve(parameters.entries().size());
  q8_program_parameters.reserve(parameters.entries().size());
  for (std::size_t parameter_index = 0U;
       parameter_index < parameters.entries().size(); ++parameter_index) {
    const engine::ParameterRegistryEntry &parameter =
        parameters.entries()[parameter_index];
    const engine::GradientRegistryEntry &gradient =
        gradients.entries()[parameter_index];
    const OptimizerParameterState &parameter_state =
        state.parameter_states()[parameter_index];
    const std::uint64_t element_count =
        parameter.shape().checked_element_count();
    const detail::CohortLayout layout =
        detail::cohort_layout(model, parameter.descriptor());
    if (layout.ordinal(0U) !=
            detail::cohort_ordinal(model, parameter.descriptor(), 0U) ||
        layout.ordinal(element_count - 1U) !=
            detail::cohort_ordinal(model, parameter.descriptor(),
                                   element_count - 1U)) {
      throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                           "device cohort projection disagrees with authority");
    }
    const bool decay =
        parameter.descriptor().kind() != configuration::ParameterKind::bias;
    if (parameter_state.uses_blockwise_q8()) {
      q8_program_parameters.push_back({
          .parameter_index = parameter_index,
          .parameter = &parameter,
          .gradient = &gradient,
          .first_moment = &std::get<Q8MomentStorage>(
              parameter_state.first_moment_storage()),
          .second_moment = &std::get<Q8MomentStorage>(
              parameter_state.second_moment_storage()),
          .cohort_layout = layout,
          .apply_weight_decay = decay,
      });
    } else {
      program_parameters.push_back({
          .parameter_index = parameter_index,
          .parameter = &parameter,
          .gradient = &gradient,
          .first_moment = &parameter_state.first_moment(),
          .second_moment = &parameter_state.second_moment(),
          .cohort_layout = layout,
          .apply_weight_decay = decay,
      });
    }
  }

  return programs;
}

} // namespace

OptimizerStepCandidate::OptimizerStepCandidate(
    engine::ParameterGenerationIdentity source_generation,
    std::uint64_t source_update_count,
    contracts::training::OptimizerStateIdentity source_optimizer_state_identity,
    engine::ParameterRegistry parameter_registry,
    OptimizerState optimizer_state)
    : BasicOptimizerStepCandidateBase(std::move(parameter_registry),
                                      std::move(optimizer_state)),
      source_generation_(std::move(source_generation)),
      source_update_count_(source_update_count),
      source_optimizer_state_identity_(
          std::move(source_optimizer_state_identity)) {}

OptimizerStepCandidate detail::OptimizerStepCandidateBuilder::candidate(
    engine::ParameterGenerationIdentity source_generation,
    std::uint64_t source_update_count,
    contracts::training::OptimizerStateIdentity source_optimizer_state_identity,
    engine::ParameterRegistry parameter_registry,
    OptimizerState optimizer_state) {
  return OptimizerStepCandidate(
      std::move(source_generation), source_update_count,
      std::move(source_optimizer_state_identity), std::move(parameter_registry),
      std::move(optimizer_state));
}

OptimizerStepCandidate
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One AdamW32 step boundary keeps validation program launch generation derivation and receipt publication together; owner=CPP Kokkos
apply_step(const configuration::ModelConfiguration &model_configuration,
           const configuration::OptimizerConfiguration &optimizer_configuration,
           const engine::ParameterRegistry &parameter_registry,
           const engine::GradientRegistry &gradient_registry,
           const OptimizerState &optimizer_state,
           const OptimizerFreezeSelection &freeze_selection,
           const OptimizerTransactionIdentity &transaction_identity) {
  return detail::optimizer_runtime_boundary(
      {
          .allocation_failed = "AdamW32 apply allocation failed",
          .extent_unrepresentable = "AdamW32 apply extent is unrepresentable",
      },
      [&] {
  // The exact optimizer bytes (OPT-STATE-001): the decay multiplier
  // 1 - learning_rate * weight_decay is rounded twice, never contracted.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
        detail::validate_state_structure(model_configuration,
                                         optimizer_configuration,
                                         parameter_registry, optimizer_state);
        detail::validate_gradients(model_configuration, parameter_registry,
                                   gradient_registry);
        if (optimizer_state.cohort_ages().update_count() ==
            std::numeric_limits<std::uint64_t>::max()) {
          throw OptimizerError(OptimizerErrorCode::update_count_overflow,
                               "optimizer update_count would wrap");
        }

        const std::uint64_t count = detail::cohort_count(model_configuration);
        for (const auto ordinal : freeze_selection.update_cohort_ordinals()) {
          if (ordinal >= count) {
            throw OptimizerError(
                OptimizerErrorCode::invalid_freeze_selection,
                "freeze cohort is outside the configured model");
          }
        }
        const float beta_one = optimizer_configuration.beta_one();
        const float beta_two = optimizer_configuration.beta_two();
        const auto programs =
            build_apply_programs(model_configuration, parameter_registry,
                                 gradient_registry, optimizer_state);

        detail::Adamw32ProgramReceipt program =
            detail::execute_adamw32_program({
                .parameters = programs.fp32,
                .q8_parameters = programs.q8,
                .first_beta_product =
                    &optimizer_state.cohort_ages().first_beta_product(),
                .second_beta_product =
                    &optimizer_state.cohort_ages().second_beta_product(),
                .cohort_count = count,
                .scalars =
                    {
                        .beta_one = beta_one,
                        .beta_two = beta_two,
                        .one_minus_beta_one = 1.0F - beta_one,
                        .one_minus_beta_two = 1.0F - beta_two,
                        .learning_rate =
                            optimizer_configuration.learning_rate(),
                        .epsilon = optimizer_configuration.optimizer_epsilon(),
                        .decay_multiplier =
                            1.0F - (optimizer_configuration.learning_rate() *
                                    optimizer_configuration.weight_decay()),
                    },
                .frozen_cohorts = freeze_selection.update_cohort_ordinals(),
            });
        if (program.parameter_states.size() !=
            parameter_registry.entries().size()) {
          throw OptimizerError(
              OptimizerErrorCode::invalid_state,
              "optimizer adapter returned an incomplete candidate");
        }
        const std::uint64_t update_count =
            optimizer_state.cohort_ages().update_count() + 1U;
        const engine::ParameterGenerationIdentity generation =
            derive_generation(model_configuration, optimizer_configuration,
                              parameter_registry, gradient_registry,
                              optimizer_state, freeze_selection, update_count,
                              transaction_identity);
        detail::PublishedProgramState published =
            detail::publish_adamw32_program_receipt(
                {
                    .model = &model_configuration,
                    .optimizer = &optimizer_configuration,
                    .parameters = &parameter_registry,
                    .update_count = update_count,
                    .generation_id = generation.value(),
                    .inventory_error_message =
                        "optimizer adapter output differs from the requested "
                        "inventory",
                },
                std::move(program));
        return detail::OptimizerStepCandidateBuilder::candidate(
            engine::ParameterGenerationIdentity(
                parameter_registry.generation_identity().value()),
            optimizer_state.cohort_ages().update_count(),
            optimizer_state.state_identity(), std::move(published.registry),
            std::move(published.state));
      });
}

} // namespace kamerton::kokkos::optimizer
