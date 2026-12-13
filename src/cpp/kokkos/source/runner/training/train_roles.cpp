#include "training_request.hpp"

namespace kamerton::kokkos::runner::detail {
namespace {

constexpr ::kamerton::runner::TrainStepRoleMessages step_role_messages{
    .invalid_digits = "train roles must be step_NNNNNNNN_input or target",
    .invalid_suffix = "train roles must be step_NNNNNNNN_input or target",
    .empty_steps = "train requires nonempty complete step pairs",
    .incomplete_pair = "train requires nonempty complete step pairs",
    .noncontiguous = "train pairs must be contiguous from ordinal zero",
};

} // namespace

std::optional<std::string_view> train_source_role(std::string_view role) {
  return ::kamerton::runner::train_step_source_role(role, step_role_messages);
}

std::vector<TrainStep>
ordered_train_steps(const contracts::protocol::RunnerRequest &request) {
  return ::kamerton::runner::parse_ordered_train_steps(request,
                                                       step_role_messages);
}

} // namespace kamerton::kokkos::runner::detail
