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

#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/engine/graph.hpp"
#include "kamerton/kokkos/optimizer/reset.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"

#include "device_port.hpp"

namespace kamerton::kokkos::optimizer::detail {

class OptimizerResetCandidateBuilder final {
public:
  [[nodiscard]] static NeuronResetLedgerState
  ledger(reset_contract::Ledger ledger);
  [[nodiscard]] static OptimizerResetCandidate
  candidate(engine::ParameterGenerationIdentity source_parameter_generation,
            std::uint64_t source_update_count,
            contracts::training::OptimizerStateIdentity
                source_optimizer_state_identity,
            std::string source_ledger_sha256,
            configuration::ModelConfiguration source_model_configuration,
            engine::ParameterRegistry parameter_registry,
            OptimizerState optimizer_state, NeuronResetLedgerState ledger_state,
            reset_contract::Event event, std::vector<std::byte> event_payload,
            std::string event_sha256);
};

class OptimizerStepCandidateBuilder final {
public:
  [[nodiscard]] static OptimizerStepCandidate
  candidate(engine::ParameterGenerationIdentity source_generation,
            std::uint64_t source_update_count,
            contracts::training::OptimizerStateIdentity
                source_optimizer_state_identity,
            engine::ParameterRegistry parameter_registry,
            OptimizerState optimizer_state);
};

class OptimizerStateBuilder final {
public:
  /** Retains immutable device moments/products with a fresh private instance
   * identity, as checkpoint restoration did, without any payload transfer. */
  [[nodiscard]] static OptimizerState
  retain_source(const OptimizerState &source);
  [[nodiscard]] static OptimizerParameterState
  parameter(std::string canonical_name,
            ::kamerton::configuration::TensorShape shape,
            OptimizerMomentStorage first_moment,
            OptimizerMomentStorage second_moment);
  [[nodiscard]] static Q8MomentStorage
  q8(OptimizerTensorView moment_code, OptimizerTensorView moment_scale,
     ::kamerton::configuration::TensorShape shape);
  [[nodiscard]] static UpdateCohortAgeState
  ages(OptimizerTensorView first_beta_product,
       OptimizerTensorView second_beta_product, std::uint64_t update_count);
  [[nodiscard]] static OptimizerState
  state(configuration::OptimizerVariant optimizer_variant,
        std::vector<OptimizerParameterState> parameter_states,
        UpdateCohortAgeState cohort_ages,
        engine::ParameterGenerationIdentity parameter_generation_identity);
};

[[nodiscard]] std::size_t native_extent(std::uint64_t extent,
                                        std::string_view role);
[[nodiscard]] std::uint64_t
cohort_count(const configuration::ModelConfiguration &model_configuration);
[[nodiscard]] CohortLayout
cohort_layout(const configuration::ModelConfiguration &model_configuration,
              const configuration::ParameterShapeDescriptor &descriptor);
[[nodiscard]] std::uint64_t
cohort_ordinal(const configuration::ModelConfiguration &model_configuration,
               const configuration::ParameterShapeDescriptor &descriptor,
               std::uint64_t flat_index);

void require_supported_variant(
    const configuration::OptimizerConfiguration &optimizer_configuration);
using ::kamerton::optimizer::representation::q8_block_count;
using ::kamerton::optimizer::representation::q8_eligible;

template <typename Unsigned>
inline void append_big_endian_unsigned(cryptography::Sha256 &digest,
                                       Unsigned value) {
  std::array<std::byte, sizeof(value)> bytes{};
  for (std::size_t index = 0U; index < bytes.size(); ++index) {
    const std::size_t shift = (bytes.size() - index - 1U) * 8U;
    bytes[index] = static_cast<std::byte>((value >> shift) & 0xffU);
  }
  digest.update(bytes);
}

inline void append_u64(cryptography::Sha256 &digest, std::uint64_t value) {
  append_big_endian_unsigned(digest, value);
}

inline void append_u32(cryptography::Sha256 &digest, std::uint32_t value) {
  append_big_endian_unsigned(digest, value);
}

inline void append_text(cryptography::Sha256 &digest, std::string_view value) {
  append_u64(digest, static_cast<std::uint64_t>(value.size()));
  digest.update(std::as_bytes(std::span(value.data(), value.size())));
}

struct OptimizerBoundaryMessages final {
  std::string_view allocation_failed;
  std::string_view extent_unrepresentable;
};

template <typename Operation>
decltype(auto) optimizer_runtime_boundary(OptimizerBoundaryMessages messages,
                                          Operation operation) {
  try {
    return operation();
  } catch (const OptimizerError &) {
    throw;
  } catch (const std::bad_alloc &) {
    throw OptimizerError(OptimizerErrorCode::allocation_failed,
                         messages.allocation_failed);
  } catch (const std::length_error &) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         messages.extent_unrepresentable);
  } catch (const std::exception &error) {
    throw OptimizerError(OptimizerErrorCode::runtime_failure, error.what());
  }
}

struct PublishedProgramState final {
  engine::ParameterRegistry registry;
  OptimizerState state;
};

struct ReceiptPublicationRequest final {
  const configuration::ModelConfiguration *model = nullptr;
  const configuration::OptimizerConfiguration *optimizer = nullptr;
  const engine::ParameterRegistry *parameters = nullptr;
  std::uint64_t update_count = 0U;
  std::string generation_id;
  std::string_view inventory_error_message;
};

struct ProgramReceiptParts final {
  std::vector<Adamw32ParameterProgramReceipt> parameter_states;
  OptimizerTensorView first_beta_product;
  OptimizerTensorView second_beta_product;
};

[[nodiscard]] PublishedProgramState
publish_adamw32_program_receipt_parts(const ReceiptPublicationRequest &request,
                                      ProgramReceiptParts parts);

template <typename Receipt>
[[nodiscard]] PublishedProgramState
publish_adamw32_program_receipt(const ReceiptPublicationRequest &request,
                                Receipt program) {
  return publish_adamw32_program_receipt_parts(
      request,
      {
          .parameter_states = std::move(program.parameter_states),
          .first_beta_product = std::move(program.first_beta_product),
          .second_beta_product = std::move(program.second_beta_product),
      });
}
void validate_parameter_registry(
    const configuration::ModelConfiguration &model_configuration,
    const engine::ParameterRegistry &parameter_registry);
void validate_state_structure(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state);
void validate_gradients(
    const configuration::ModelConfiguration &model_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const engine::GradientRegistry &gradient_registry);

} // namespace kamerton::kokkos::optimizer::detail
