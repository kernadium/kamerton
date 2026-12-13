#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "diagnostics_internal.hpp"

namespace kamerton::diagnostics::detail {

inline constexpr std::string_view binary32_representation = "binary32";
inline constexpr std::string_view blockwise_q8_representation = "blockwise_q8";
inline constexpr std::uint64_t blockwise_q8_block_size = 256U;
inline constexpr std::uint64_t blockwise_q8_element_threshold = 4096U;
inline constexpr std::uint32_t maximum_reset_generation = 30'023'997U;

// Synchronous immutable snapshot borrows must not copy or rebind authorities.
// Owner: CPP shared.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct CompletedResetContext final {
  const configuration::AdmittedConfiguration &configuration;
  std::reference_wrapper<const configuration::AuthenticatedInitializationRecord>
      initialization;
  const DiagnosticResetPlan &reset_plan;
  const CompletedResetStateSnapshot &before;
  const CompletedResetStateSnapshot &after;
  const CompletedResetEventSnapshot &reset_event;
  std::string_view expected_action_identity_sha256;
  const CompletedResetMaterialReplay &material_replay;
  const CompletedResetQ8Replay &q8_replay;
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

[[noreturn]] void fail(CompletedResetValidationRule rule);
void require_binary32_payload(const CompletedResetBinary32Payload &payload,
                              std::size_t expected_count,
                              CompletedResetValidationRule rule);
void require_byte_payload(const CompletedResetBytePayload &payload,
                          std::size_t expected_count,
                          CompletedResetValidationRule rule);
void require_finite(std::span<const std::uint32_t> bits,
                    bool require_nonnegative);
[[nodiscard]] std::string_view expected_representation(
    configuration::OptimizerVariant optimizer_variant,
    const configuration::ParameterShapeDescriptor &descriptor);
[[nodiscard]] std::uint64_t intermediate_cohort_ordinal(
    const configuration::ModelConfiguration &configuration,
    std::uint64_t block_number, std::uint64_t intermediate_index);
[[nodiscard]] std::vector<std::uint8_t>
selected_elements(const configuration::ParameterShapeDescriptor &descriptor,
                  std::span<const CompletedResetEventSliceSnapshot> slices);
[[nodiscard]] std::size_t
dimension(const configuration::ParameterShapeDescriptor &descriptor,
          std::size_t axis);

void authenticate_snapshot(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::ParameterShapePlan &parameter_plan,
    const CompletedResetStateSnapshot &snapshot);
void authenticate_event(const CompletedResetContext &context);
[[nodiscard]] std::vector<CompletedResetMaterialSlice>
authenticate_material(const CompletedResetContext &context);
void require_parameter_postconditions(
    const CompletedResetContext &context,
    const configuration::ParameterShapePlan &parameter_plan,
    std::span<const CompletedResetMaterialSlice> material);
void require_optimizer_postconditions(
    const CompletedResetContext &context,
    const configuration::ParameterShapePlan &parameter_plan);
void require_cohort_postconditions(const CompletedResetContext &context);

} // namespace kamerton::diagnostics::detail
