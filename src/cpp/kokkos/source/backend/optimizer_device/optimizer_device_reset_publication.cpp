#include "../../optimizer/device_program/reset_state.hpp"
#include "optimizer_device_internal.hpp"

#include <type_traits>
#include <utility>

// Rule: modernize-concat-nested-namespaces
// Reason: clang-format 22 repeatedly expands the joined inline namespace's
// end comment. Keep the same inline namespace/ABI.
// Owner: CPP Kokkos
// NOLINTNEXTLINE(modernize-concat-nested-namespaces)
namespace kamerton::kokkos::optimizer::detail {
inline namespace device_adapter_internal {
void reencode_reset_q8_parameters(
    std::span<PendingResetParameter> pending,
    const CohortProgramContext &context,
    std::vector<DeviceIndexStorage> &selection_owners) {
  const auto &execution_space = context.execution_space;
  const auto &status = context.status;
  for (PendingResetParameter &target : pending) {
    const auto *q8 = std::get_if<PendingQ8Moments>(&target.moments);
    if (q8 == nullptr || target.reset_indices.empty()) {
      continue;
    }
    const Q8MomentStorage &old_first =
        std::get<Q8MomentStorage>(target.source_state->first_moment_storage());
    const Q8MomentStorage &old_second =
        std::get<Q8MomentStorage>(target.source_state->second_moment_storage());
    DeviceIndexStorage selected = upload_reset_indices(
        target.reset_indices,
        target.source->canonical_name() + ".reset.selected_indices");
    const std::uint64_t element_count =
        target.source->shape().checked_element_count();
    Kokkos::parallel_for(
        "kamerton_reset_reencode_q8_blocks",
        DeviceRange(execution_space, 0U, old_first.block_count()),
        device_program::ReencodeResetQ8Blocks{
            .old_first_code =
                authenticated_byte_storage(old_first.moment_code()),
            .old_first_scale =
                authenticated_float_storage(old_first.moment_scale()),
            .old_second_code =
                authenticated_byte_storage(old_second.moment_code()),
            .old_second_scale =
                authenticated_float_storage(old_second.moment_scale()),
            .next_first_code = q8->first_code,
            .next_first_scale = q8->first_scale,
            .next_second_code = q8->second_code,
            .next_second_scale = q8->second_scale,
            .selected_indices = selected,
            .status = status,
            .element_count = element_count,
            .matrix_width = target.source->shape().dimension(1U),
            .axis = target.reset_axis,
        });
    require_successful_launch("optimizer reset q8 block reencode");
    selection_owners.push_back(std::move(selected));
  }
}
std::vector<Adamw32ParameterProgramReceipt>
publish_reset_parameters(std::span<PendingResetParameter> pending) {
  std::vector<Adamw32ParameterProgramReceipt> candidate_states;
  candidate_states.reserve(pending.size());
  for (PendingResetParameter &target : pending) {
    const auto publish_slot = [&](bool first_slot) -> OptimizerMomentStorage {
      return std::visit(
          [&](auto &moments) -> OptimizerMomentStorage {
            using Moments = std::remove_cvref_t<decltype(moments)>;
            const auto &shape = target.source->shape();
            if constexpr (std::is_same_v<Moments, PendingFp32Moments>) {
              auto &slot = first_slot ? moments.first : moments.second;
              return owned_view(std::move(slot), shape);
            } else {
              auto &code =
                  first_slot ? moments.first_code : moments.second_code;
              auto &scale =
                  first_slot ? moments.first_scale : moments.second_scale;
              return publish_q8_moment(std::move(code), std::move(scale),
                                       shape);
            }
          },
          target.moments);
    };
    candidate_states.push_back({
        .parameter_index = target.parameter_index,
        .parameter_entry = engine::detail::ParameterRegistryBuilder::entry(
            target.source->descriptor(), std::move(target.parameter)),
        .first_moment = publish_slot(true),
        .second_moment = publish_slot(false),
    });
  }
  return candidate_states;
}
} // namespace device_adapter_internal
} // namespace kamerton::kokkos::optimizer::detail
