#include "completed_reset_internal.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

void require_binding(const CompletedResetEventSliceSnapshot &expected,
                     const CompletedResetMaterialSlice &actual) {
  const bool valid = actual.selection() == expected &&
                     actual.up_projection_event_sha256() ==
                         expected.up_projection_row_sha256() &&
                     actual.gate_projection_event_sha256() ==
                         expected.gate_projection_row_sha256() &&
                     actual.down_projection_event_sha256() ==
                         expected.down_projection_column_sha256();
  if (!valid) {
    fail(CompletedResetValidationRule::material_replay);
  }
}

void require_payloads(const CompletedResetMaterialSlice &slice) {
  require_binary32_payload(slice.up_projection_row(),
                           slice.up_projection_row().bits().size(),
                           CompletedResetValidationRule::material_replay);
  require_binary32_payload(slice.gate_projection_row(),
                           slice.gate_projection_row().bits().size(),
                           CompletedResetValidationRule::material_replay);
  require_binary32_payload(slice.down_projection_column(),
                           slice.down_projection_column().bits().size(),
                           CompletedResetValidationRule::material_replay);
}

} // namespace

std::vector<CompletedResetMaterialSlice>
authenticate_material(const CompletedResetContext &context) {
  const auto &fields = context.reset_event.fields();
  const auto request = CompletedResetAccess::material_request(
      context.configuration.configuration_sha256(),
      context.before.fields().parameter_generation_id, fields.parameter_seed,
      fields.initialization_identity_sha256,
      context.reset_event.selected_slices());
  auto replayed = context.material_replay.replay(request);
  if (!replayed.has_value() ||
      replayed->size() != context.reset_event.selected_slices().size()) {
    fail(CompletedResetValidationRule::material_replay);
  }
  for (std::size_t index = 0U; index < replayed->size(); ++index) {
    require_binding(context.reset_event.selected_slices()[index],
                    replayed->at(index));
    require_payloads(replayed->at(index));
  }
  return std::move(*replayed);
}

} // namespace kamerton::diagnostics::detail
