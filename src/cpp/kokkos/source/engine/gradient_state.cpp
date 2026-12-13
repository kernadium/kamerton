#include "kamerton/kokkos/engine/gradient_state.hpp"

#include <Kokkos_Core.hpp>

#include <cmath>
#include <new>
#include <stdexcept>
#include <utility>

#include "../backend/device_storage/device_tensor_internal.hpp"
#include "graph/graph_internal.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "state/state_internal.hpp"

namespace kamerton::kokkos::engine {
using namespace detail::state_internal;
std::vector<std::byte> dump_gradients(const GradientRegistry &gradients) {
  try {
    const auto plan = configuration::plan_parameter_shapes(
        detail::GradientRegistryAuthorityAccess::producer_model(gradients));
    if (gradients.entries().size() != plan.size()) {
      throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                        "gradient snapshot requires the complete inventory");
    }
    std::vector<detail::HostParameter> captured;
    captured.reserve(plan.size());
    std::size_t index = 0U;
    for (const auto descriptor : plan) {
      const auto &entry = gradients.entries()[index++];
      if (entry.canonical_name() != descriptor.name().canonical_name() ||
          entry.shape() != descriptor.shape()) {
        throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                          "gradient snapshot differs from its model plan");
      }
      const auto view = entry.view();
      const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                            view.storage());
      std::vector<float> values;
      values.reserve(host.extent(0));
      for (std::size_t element = 0U; element < host.extent(0); ++element) {
        if (!std::isfinite(host(element))) {
          throw backend::DeviceError(
              backend::DeviceErrorCode::non_finite,
              "gradient snapshot contains a nonfinite value");
        }
        values.push_back(host(element));
      }
      captured.push_back(
          {.descriptor = descriptor, .values = std::move(values)});
    }
    return encode_state(records_from_parameters(captured),
                        resource_budget(plan));
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "Kokkos gradient snapshot allocation failed");
  } catch (const std::length_error &) {
    throw EngineError(EngineErrorCode::extent_unrepresentable,
                      "Kokkos gradient snapshot extent is unrepresentable");
  }
}

GradientRegistry load_gradients(const InitializedEngine &engine,
                                std::span<const std::byte> bytes,
                                std::string_view expected_sha256,
                                std::string batch_identity) {
  if (!::kamerton::configuration::is_valid_batch_identity(batch_identity)) {
    throw EngineError(EngineErrorCode::invalid_batch_identity,
                      "gradient snapshot batch identity is not canonical");
  }
  try {
    const auto plan =
        configuration::plan_parameter_shapes(engine.model_configuration());
    require_registry_inventory(plan, engine.parameter_registry());
    const auto pack =
        authenticate_state(bytes, expected_sha256, resource_budget(plan));
    // Validate every record and every finite value before allocating device
    // state.
    const auto parameters = [&] {
      try {
        return parameters_from_records(plan, pack);
      } catch (const EngineError &error) {
        if (error.code() == EngineErrorCode::parameter_inventory_mismatch) {
          throw EngineError(
              EngineErrorCode::gradient_inventory_mismatch,
              "gradient snapshot differs from its parameter inventory");
        }
        if (error.code() == EngineErrorCode::nonfinite_parameter) {
          throw backend::DeviceError(
              backend::DeviceErrorCode::non_finite,
              "gradient snapshot contains a nonfinite value");
        }
        throw;
      }
    }();
    std::vector<GradientRegistryEntry> entries;
    entries.reserve(parameters.size());
    for (const auto &parameter : parameters) {
      auto storage =
          backend::detail::upload_host_storage<backend::DeviceFloatStorage>(
              parameter.values,
              "gradient_snapshot." +
                  parameter.descriptor.name().canonical_name());
      entries.push_back(detail::GradientRegistryBuilder::entry(
          parameter.descriptor.name().canonical_name(), std::move(storage),
          parameter.descriptor.shape()));
    }
    Kokkos::fence();
    return detail::GradientRegistryBuilder::registry(
        std::move(entries),
        ParameterGenerationIdentity(
            engine.parameter_generation_identity().value()),
        std::move(batch_identity), engine.model_configuration());
  } catch (const std::bad_alloc &) {
    throw EngineError(EngineErrorCode::allocation_failed,
                      "Kokkos gradient snapshot load allocation failed");
  } catch (const std::length_error &) {
    throw EngineError(
        EngineErrorCode::extent_unrepresentable,
        "Kokkos gradient snapshot load extent is unrepresentable");
  }
}

} // namespace kamerton::kokkos::engine
