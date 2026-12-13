#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine {
namespace detail {
class ParameterRegistryBuilder;
template <backend::DeviceComputeElement Element> class ComputeParameterEntry;
} // namespace detail
class ResidentPredictionOwner;

using ParameterGenerationIdentity =
    ::kamerton::configuration::BasicParameterGenerationIdentity<
        EngineError, EngineErrorCode::invalid_parameter_generation_identity>;

/** Immutable engine-owned binary32 parameter allocation. */
class ParameterRegistryEntry final
    : public ::kamerton::configuration::ParameterDescriptorEntryBase {
public:
  [[nodiscard]] backend::DeviceTensorView view() const;

private:
  friend class detail::ParameterRegistryBuilder;
  template <backend::DeviceComputeElement Element>
  friend class detail::ComputeParameterEntry;
  ParameterRegistryEntry(configuration::ParameterShapeDescriptor descriptor,
                         backend::DeviceFloatStorage storage);

  backend::DeviceFloatStorage storage_;
};

/** Complete immutable GRAPH-001 parameter inventory in graph order. */
class ParameterRegistry final
    : public ::kamerton::configuration::CanonicalEntryRegistryBase<
          ParameterRegistryEntry> {
public:
  ParameterRegistry(const ParameterRegistry &) = delete;
  ParameterRegistry &operator=(const ParameterRegistry &) = delete;
  ParameterRegistry(ParameterRegistry &&) noexcept = default;
  ParameterRegistry &operator=(ParameterRegistry &&other) noexcept;
  ~ParameterRegistry() = default;

  [[nodiscard]] const ParameterGenerationIdentity &
  generation_identity() const & noexcept {
    return generation_identity_;
  }
  [[nodiscard]] const ParameterGenerationIdentity &
  generation_identity() const && = delete;

private:
  friend class detail::ParameterRegistryBuilder;
  friend class ResidentPredictionOwner;
  // Replacing a registry retires prepared borrows, even for equal byte hashes.
  // Destruction alone does not: retained immutable device handles stay valid.
  struct ParameterRevision final {
    bool current = true;
  };
  ParameterRegistry(std::vector<ParameterRegistryEntry> entries,
                    ParameterGenerationIdentity generation_identity);

  ParameterGenerationIdentity generation_identity_;
  std::shared_ptr<ParameterRevision> revision_ =
      std::make_shared<ParameterRevision>();
};

namespace detail {

class ParameterRegistryBuilder final {
public:
  [[nodiscard]] static ParameterRegistryEntry
  entry(configuration::ParameterShapeDescriptor descriptor,
        backend::DeviceFloatStorage storage);
  [[nodiscard]] static ParameterRegistry
  registry(std::vector<ParameterRegistryEntry> entries,
           ParameterGenerationIdentity generation_identity);
};

} // namespace detail
} // namespace kamerton::kokkos::engine
