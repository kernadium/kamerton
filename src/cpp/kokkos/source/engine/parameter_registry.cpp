#include "kamerton/kokkos/engine/parameter_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <utility>

#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine {

ParameterRegistryEntry::ParameterRegistryEntry(
    configuration::ParameterShapeDescriptor descriptor,
    backend::DeviceFloatStorage storage)
    : ParameterDescriptorEntryBase(std::move(descriptor)),
      storage_(std::move(storage)) {
  if (shape().checked_element_count() != storage_.extent(0)) {
    throw EngineError(EngineErrorCode::parameter_plan_mismatch,
                      "parameter extent disagrees with its shape descriptor");
  }
}

backend::DeviceTensorView ParameterRegistryEntry::view() const {
  return backend::DeviceTensorView(
      storage_, contracts::TensorViewDescriptor::contiguous(
                    shape(), static_cast<std::uint64_t>(storage_.extent(0)),
                    contracts::StorageIdentity::for_owner(storage_),
                    contracts::ElementDataType::binary32));
}

ParameterRegistry::ParameterRegistry(
    std::vector<ParameterRegistryEntry> entries,
    ParameterGenerationIdentity generation_identity)
    : CanonicalEntryRegistryBase(std::move(entries)),
      generation_identity_(std::move(generation_identity)) {}

ParameterRegistry &
ParameterRegistry::operator=(ParameterRegistry &&other) noexcept {
  if (this != &other) {
    if (revision_) {
      revision_->current = false;
    }
    CanonicalEntryRegistryBase::operator=(std::move(other));
    generation_identity_ = std::move(other.generation_identity_);
    revision_ = std::move(other.revision_);
  }
  return *this;
}

ParameterRegistryEntry detail::ParameterRegistryBuilder::entry(
    configuration::ParameterShapeDescriptor descriptor,
    backend::DeviceFloatStorage storage) {
  return ParameterRegistryEntry(std::move(descriptor), std::move(storage));
}

ParameterRegistry detail::ParameterRegistryBuilder::registry(
    std::vector<ParameterRegistryEntry> entries,
    ParameterGenerationIdentity generation_identity) {
  return ParameterRegistry(std::move(entries), std::move(generation_identity));
}

} // namespace kamerton::kokkos::engine
