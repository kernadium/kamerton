#include "train_internal.hpp"

#include <cstdint>

#include "../../optimizer/persistence/persistence_internal.hpp"
#include "kamerton/tensorpack/serialization.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include "../../backend/hip_device/hip_device_executor.hpp"
#endif

namespace kamerton::hip::runner::detail {

TrainingMaterializationBytes training_materialization_bytes(
    const configuration::AdmittedConfiguration &configuration) {
  namespace wire = ::kamerton::tensorpack::serialization;
  try {
    const auto &model = configuration.model_configuration();
    const auto primary = engine::capacity::known_parameter_payload_bytes(model);
    const auto &selected_optimizer = configuration.optimizer_configuration();
    if (!selected_optimizer.has_value()) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "resident train requires an optimizer configuration");
    }
    const auto moments =
        optimizer::detail::state_resource_budget(model, *selected_optimizer)
            .maximum_total_payload_bytes;
    const auto count = configuration::plan_parameter_shapes(model).size();
    const bool bf16 =
        configuration.execution_configuration().data_types().compute ==
        configuration::NumericDataType::bf16;
    auto compute = bf16 ? primary / 2U : primary;
    if (bf16) {
      // BF16 graph storage retains FP32 conversion staging plus one status per
      // parameter.
      compute = wire::checked_add(
          compute,
          wire::checked_add(
              primary, wire::checked_multiply(count, sizeof(std::uint32_t))));
    }
    // Original artifact bytes and decoded primary/moment owners coexist.
    auto host = wire::checked_add(wire::checked_multiply(primary, 2U),
                                  wire::checked_multiply(moments, 2U));
    host = wire::checked_add(
        host,
        wire::checked_multiply(count, sizeof(engine::ParameterRegistryEntry)));
    auto device = wire::checked_add(wire::checked_multiply(primary, 3U),
                                    wire::checked_multiply(moments, 2U));
    device = wire::checked_add(device, compute);
    return {.host = host, .device = device};
  } catch (const tensorpack::TensorPackFormatError &error) {
    throw engine::EngineError(engine::EngineErrorCode::resource_budget_overflow,
                              error.what());
  }
}

void require_training_host_materialization(
    const configuration::AdmittedConfiguration &configuration,
    const std::optional<engine::capacity::MaterializationLimit> &limit) {
  if (limit.has_value()) {
    engine::capacity::require_known_materialization(
        training_materialization_bytes(configuration).host, limit,
        "ordinary training host");
  }
}

#ifdef KAMERTON_HAS_HIP_DEVICE
void require_training_capacity(
    const configuration::AdmittedConfiguration &configuration,
    const backend::HipDeviceExecutor &executor,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit) {
  namespace wire = ::kamerton::tensorpack::serialization;
  if (!host_limit.has_value() &&
      (executor.is_integrated() || executor.total_memory_bytes() == 0U)) {
    return;
  }
  const auto known = training_materialization_bytes(configuration);
  auto host = known.host;
  if (executor.is_integrated()) {
    host = wire::checked_add(host, known.device);
  } else if (executor.total_memory_bytes() != 0U) {
    engine::capacity::require_known_materialization(
        known.device,
        engine::capacity::MaterializationLimit{
            .bytes = executor.total_memory_bytes(),
            .source = "runtime_query:hipDeviceProp.totalGlobalMem",
        },
        "ordinary training device");
  }
  engine::capacity::require_known_materialization(host, host_limit,
                                                  "ordinary training host");
}
#endif

} // namespace kamerton::hip::runner::detail
