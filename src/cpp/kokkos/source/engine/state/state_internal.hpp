#pragma once

#include "../parameter_materialization/parameter_materialization.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::engine::detail::state_internal {

[[nodiscard]] std::uint64_t checked_add(std::uint64_t left,
                                        std::uint64_t right);
[[nodiscard]] std::uint64_t checked_multiply(std::uint64_t left,
                                             std::uint64_t right);
[[nodiscard]] std::size_t native_extent(std::uint64_t extent,
                                        std::string_view role);
[[nodiscard]] tensorpack::ResourceBudget
resource_budget(const configuration::ParameterShapePlan &plan);
void require_registry_inventory(const configuration::ParameterShapePlan &plan,
                                const ParameterRegistry &registry);
[[nodiscard]] std::vector<HostParameter>
capture_parameters(const configuration::ParameterShapePlan &plan,
                   const ParameterRegistry &registry);
[[nodiscard]] std::vector<tensorpack::TensorRecord>
records_from_parameters(std::span<const HostParameter> parameters);
[[nodiscard]] std::vector<float>
binary32_values(const tensorpack::TensorRecord &record);
[[nodiscard]] std::vector<HostParameter>
parameters_from_records(const configuration::ParameterShapePlan &plan,
                        const tensorpack::TensorPack &pack);
[[nodiscard]] tensorpack::TensorPack
authenticate_state(std::span<const std::byte> bytes,
                   std::string_view expected_sha256,
                   tensorpack::ResourceBudget budget);
[[nodiscard]] std::vector<std::byte>
encode_state(std::span<const tensorpack::TensorRecord> records,
             tensorpack::ResourceBudget budget);

} // namespace kamerton::kokkos::engine::detail::state_internal
