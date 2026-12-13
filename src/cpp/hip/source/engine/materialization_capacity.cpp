#include "kamerton/hip/engine/materialization_capacity.hpp"

#include <string>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::engine::capacity {
namespace wire = ::kamerton::tensorpack::serialization;

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right,
                          std::string_view context) {
  try {
    return wire::checked_add(left, right);
  } catch (const wire::TensorPackFormatError &) {
    throw EngineError(EngineErrorCode::resource_budget_overflow,
                      std::string(context) + " addition overflowed");
  }
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               std::string_view context) {
  try {
    return wire::checked_multiply(left, right);
  } catch (const wire::TensorPackFormatError &) {
    throw EngineError(EngineErrorCode::resource_budget_overflow,
                      std::string(context) + " multiplication overflowed");
  }
}

std::uint64_t
known_parameter_payload_bytes(const configuration::ModelConfiguration &model) {
  std::uint64_t scalars = 0U;
  visit_parameter_prototypes(
      model, [&](const auto &descriptor, std::uint64_t copies) {
        scalars = checked_add(
            scalars,
            checked_multiply(copies, descriptor.shape().checked_element_count(),
                             "parameter materialization"),
            "parameter materialization");
      });
  return checked_multiply(scalars, sizeof(float), "parameter materialization");
}

std::uint64_t known_parameter_materialization_bytes(
    const configuration::ModelConfiguration &model) {
  const auto plan = configuration::plan_parameter_shapes(model);
  // Entry objects contain actual inline descriptor/shape/vector metadata.
  // Their separate FP32 backing storage is counted once, not as a second
  // sizeof traversal. Dynamic strings/allocator overhead remain unmeasured.
  return checked_add(known_parameter_payload_bytes(model),
                     checked_multiply(plan.size(),
                                      sizeof(ParameterRegistryEntry),
                                      "parameter materialization"),
                     "parameter materialization");
}

void require_parameter_materialization(
    const configuration::ModelConfiguration &model,
    const std::optional<MaterializationLimit> &limit) {
  if (!limit.has_value()) {
    return;
  }
  require_known_materialization(known_parameter_materialization_bytes(model),
                                limit, "parameter");
}

void require_known_materialization(
    std::uint64_t bytes, const std::optional<MaterializationLimit> &limit,
    std::string_view role) {
  if (limit.has_value() && bytes > limit->bytes) {
    throw EngineError(
        EngineErrorCode::allocation_failed,
        std::string(role) + " materialization known-byte lower bound " +
            std::to_string(bytes) + " exceeds limit " +
            std::to_string(limit->bytes) + " from " + limit->source);
  }
}

void require_state_materialization(
    const configuration::ModelConfiguration &model,
    std::uint64_t payload_copies, std::uint64_t registries,
    const std::optional<MaterializationLimit> &limit) {
  if (!limit.has_value()) {
    return;
  }
  if (payload_copies < registries) {
    throw EngineError(EngineErrorCode::resource_budget_overflow,
                      "state materialization copy inventory is invalid");
  }
  const auto payload = known_parameter_payload_bytes(model);
  const auto registry = known_parameter_materialization_bytes(model);
  auto bytes =
      checked_add(checked_multiply(registry, registries),
                  checked_multiply(payload, payload_copies - registries));
  bytes = checked_add(
      bytes,
      checked_multiply(configuration::plan_parameter_shapes(model).size(),
                       sizeof(tensorpack::TensorRecord)));
  require_known_materialization(bytes, limit, "parameter state");
}

} // namespace kamerton::hip::engine::capacity
