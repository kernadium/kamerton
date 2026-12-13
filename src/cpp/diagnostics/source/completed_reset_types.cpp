#include "diagnostics_internal.hpp"

#include <utility>

namespace kamerton::diagnostics::detail {

CompletedResetMaterialReplayRequest CompletedResetAccess::material_request(
    std::string_view configuration_sha256,
    std::string_view current_parameter_generation_id,
    std::string_view parameter_seed,
    std::string_view initialization_identity_sha256,
    std::span<const CompletedResetEventSliceSnapshot> selected_slices) {
  return CompletedResetMaterialReplayRequest(
      configuration_sha256, current_parameter_generation_id, parameter_seed,
      initialization_identity_sha256, selected_slices);
}

CompletedResetQ8ReplayRequest CompletedResetAccess::q8_request(
    const configuration::ParameterShapeDescriptor &parameter,
    CompletedResetMomentKind moment_kind,
    const CompletedResetMomentSnapshot &before,
    std::span<const std::uint8_t> selected_elements) {
  return CompletedResetQ8ReplayRequest(parameter, moment_kind, before,
                                       selected_elements);
}

CompletedResetValidation
CompletedResetAccess::receipt(std::string pre_parameter_generation_id,
                              std::string post_parameter_generation_id,
                              std::string reset_event_sha256,
                              std::size_t validated_selection_count) {
  return CompletedResetValidation(std::move(pre_parameter_generation_id),
                                  std::move(post_parameter_generation_id),
                                  std::move(reset_event_sha256),
                                  validated_selection_count);
}

} // namespace kamerton::diagnostics::detail
