#include "state_internal.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail::state_internal {
namespace shared_tensorpack = ::kamerton::kokkos::tensorpack;

[[nodiscard]] std::uint64_t checked_add(std::uint64_t left,
                                        std::uint64_t right) {
  return ::kamerton::configuration::checked_add_u64(left, right, [] {
    return EngineError(EngineErrorCode::resource_budget_overflow,
                       "engine-state resource budget addition overflowed");
  });
}

[[nodiscard]] std::uint64_t checked_multiply(std::uint64_t left,
                                             std::uint64_t right) {
  return ::kamerton::configuration::checked_multiply_u64(left, right, [] {
    return EngineError(
        EngineErrorCode::resource_budget_overflow,
        "engine-state resource budget multiplication overflowed");
  });
}

[[nodiscard]] std::size_t native_extent(std::uint64_t extent,
                                        std::string_view role) {
  return ::kamerton::configuration::checked_native_extent(
      extent, role, [](const std::string &message) {
        return EngineError(EngineErrorCode::extent_unrepresentable, message);
      });
}

[[nodiscard]] shared_tensorpack::ResourceBudget
resource_budget(const configuration::ParameterShapePlan &plan) {
  return ::kamerton::tensorpack::parameter_plan_resource_budget<
      EngineError, EngineErrorCode::resource_budget_overflow>(
      plan,
      [](const auto &shape_plan, const auto &consume) {
        ::kamerton::configuration::visit_parameter_prototypes(shape_plan,
                                                              consume);
      },
      checked_add, checked_multiply);
}

void require_registry_inventory(const configuration::ParameterShapePlan &plan,
                                const ParameterRegistry &registry) {
  ::kamerton::configuration::require_parameter_registry_inventory<
      ParameterRegistry, EngineError,
      EngineErrorCode::parameter_inventory_mismatch>(plan, registry);
}

[[nodiscard]] std::vector<detail::HostParameter>
capture_parameters(const configuration::ParameterShapePlan &plan,
                   const ParameterRegistry &registry) {
  require_registry_inventory(plan, registry);
  std::vector<detail::HostParameter> captured;
  captured.reserve(native_extent(plan.size(), "parameter count"));
  for (const ParameterRegistryEntry &entry : registry.entries()) {
    const backend::DeviceTensorView view = entry.view();
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                          view.storage());
    const std::size_t element_count = native_extent(
        entry.shape().checked_element_count(), "parameter element count");
    if (host.extent(0) != element_count) {
      throw EngineError(
          EngineErrorCode::parameter_inventory_mismatch,
          "engine-state device snapshot extent changed during capture");
    }
    std::vector<float> values;
    values.reserve(element_count);
    for (std::size_t index = 0U; index < element_count; ++index) {
      const float value = host(index);
      if (!std::isfinite(value)) {
        throw EngineError(EngineErrorCode::nonfinite_parameter,
                          "engine-state snapshot contains a nonfinite value");
      }
      values.push_back(value);
    }
    captured.push_back(detail::HostParameter{
        .descriptor = entry.descriptor(),
        .values = std::move(values),
    });
  }
  require_registry_inventory(plan, registry);
  return captured;
}

[[nodiscard]] std::vector<shared_tensorpack::TensorRecord>
records_from_parameters(std::span<const detail::HostParameter> parameters) {
  std::vector<shared_tensorpack::TensorRecord> records;
  records.reserve(parameters.size());
  for (const detail::HostParameter &parameter : parameters) {
    records.push_back(::kamerton::tensorpack::make_binary32_tensor_record(
        parameter.descriptor.name().canonical_name(),
        parameter.descriptor.shape().dimensions(), parameter.values, [] {
          return EngineError(
              EngineErrorCode::resource_budget_overflow,
              "engine-state payload extent overflowed native size");
        }));
  }
  return records;
}

[[nodiscard]] std::vector<float>
binary32_values(const shared_tensorpack::TensorRecord &record) {
  std::vector<float> values =
      ::kamerton::tensorpack::decode_checked_binary32_values(record, [] {
        return EngineError(EngineErrorCode::parameter_inventory_mismatch,
                           "engine-state binary32 payload has a partial value");
      });
  for (const float value : values) {
    if (!std::isfinite(value)) {
      throw EngineError(EngineErrorCode::nonfinite_parameter,
                        "engine-state TensorPack contains a nonfinite value");
    }
  }
  return values;
}

[[nodiscard]] std::vector<detail::HostParameter>
parameters_from_records(const configuration::ParameterShapePlan &plan,
                        const shared_tensorpack::TensorPack &pack) {
  std::vector<detail::HostParameter> parameters;
  parameters.reserve(native_extent(plan.size(), "parameter count"));
  ::kamerton::tensorpack::for_each_plan_binary32_record<
      EngineError, EngineErrorCode::parameter_inventory_mismatch>(
      plan, pack, [&](const auto &descriptor, const auto &record) {
        parameters.push_back(detail::HostParameter{
            .descriptor = descriptor,
            .values = binary32_values(record),
        });
      });
  return parameters;
}

[[nodiscard]] shared_tensorpack::TensorPack
authenticate_state(std::span<const std::byte> bytes,
                   std::string_view expected_sha256,
                   shared_tensorpack::ResourceBudget budget) {
  return ::kamerton::tensorpack::read_tensor_pack_or_throw<
      EngineError, EngineErrorCode::tensorpack_refused>(bytes, expected_sha256,
                                                        budget);
}

[[nodiscard]] std::vector<std::byte>
encode_state(std::span<const shared_tensorpack::TensorRecord> records,
             shared_tensorpack::ResourceBudget budget) {
  return ::kamerton::tensorpack::write_tensor_pack_or_throw<
      EngineError, EngineErrorCode::tensorpack_refused>(records, budget);
}

} // namespace kamerton::kokkos::engine::detail::state_internal
