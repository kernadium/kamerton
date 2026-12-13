#include "compute_parameters.hpp"
#include "compute_tensor.hpp"

#include <optional>
#include <type_traits>
#include <utility>

#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {

template <backend::DeviceComputeElement Element>
ComputeParameterEntry<Element>::ComputeParameterEntry(
    const ParameterRegistryEntry &source)
    : name_(source.canonical_name()), shape_(source.shape()), storage_([&] {
        if constexpr (std::is_same_v<Element, float>) {
          // Retain the immutable allocation with a stable descriptor owner.
          return std::make_unique<backend::DeviceStorage<Element>>(
              source.storage_);
        } else {
          return compute_storage<Element>(source.view());
        }
      }()),
      view_(canonical_view(*storage_, shape_)) {}

template <backend::DeviceComputeElement Element>
ComputeParameterEntry<Element>::ComputeParameterEntry(
    std::string name, ::kamerton::configuration::TensorShape shape,
    backend::DeviceStorage<Element> restored)
    : name_(std::move(name)), shape_(shape),
      storage_(std::make_unique<backend::DeviceStorage<Element>>(
          std::move(restored))),
      view_(canonical_view(*storage_, shape_)) {}

template <backend::DeviceComputeElement Element>
ComputeParameterRegistry<Element>::ComputeParameterRegistry(
    const ParameterRegistry &source) {
  std::optional<backend::detail::ScopedDeferredStatusPhase> local_phase;
  if constexpr (!std::is_same_v<Element, float>) {
    if (backend::detail::ScopedDeferredStatusPhase::active() == nullptr) {
      local_phase.emplace("kamerton_kokkos_compute_parameters_status");
    }
  }
  entries_.reserve(source.entries().size());
  for (const auto &entry : source.entries()) {
    entries_.emplace_back(entry);
  }
  if (local_phase.has_value()) {
    local_phase->complete_and_validate(
        {
            .launch_error_context = "Kokkos compute-parameter conversion",
            .completion_fence_label =
                "Kamerton ordinary compute-parameter completion",
        },
        "execution Kokkos dtype conversion");
  }
}

template <backend::DeviceComputeElement Element>
ComputeParameterRegistry<Element>::ComputeParameterRegistry(
    std::vector<ComputeParameterEntry<Element>> entries)
    : entries_(std::move(entries)) {}

template <backend::DeviceComputeElement Element>
const ComputeParameterEntry<Element> &
ComputeParameterRegistry<Element>::get(std::string_view name) const {
  for (const auto &entry : entries_) {
    if (entry.canonical_name() == name) {
      return entry;
    }
  }
  throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                    "retained compute parameter registry is missing an entry");
}

template class ComputeParameterEntry<float>;
template class ComputeParameterEntry<backend::DeviceBFloat16>;
template class ComputeParameterRegistry<float>;
template class ComputeParameterRegistry<backend::DeviceBFloat16>;

} // namespace kamerton::kokkos::engine::detail
