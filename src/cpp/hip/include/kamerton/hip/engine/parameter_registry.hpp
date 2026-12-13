#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/engine/engine_error.hpp"

namespace kamerton::hip::engine {
namespace detail {
class ParameterRegistryBuilder;
}

using ParameterGenerationIdentity =
    ::kamerton::configuration::BasicParameterGenerationIdentity<
        EngineError, EngineErrorCode::invalid_parameter_generation_identity>;

/** Immutable, privately owned binary32 parameter tensor. */
class ParameterRegistryEntry final
    : public ::kamerton::configuration::ParameterDescriptorEntryBase {
public:
  [[nodiscard]] const dtypes::OwnedTensor<float> &tensor() const & noexcept {
    return tensor_;
  }
  [[nodiscard]] const dtypes::OwnedTensor<float> &tensor() const && = delete;

private:
  friend class detail::ParameterRegistryBuilder;
  ParameterRegistryEntry(configuration::ParameterShapeDescriptor descriptor,
                         std::vector<float> values);

  dtypes::OwnedTensor<float> tensor_;
};

/** Complete immutable GRAPH-001 parameter inventory in graph order. */
class ParameterRegistry final
    : public ::kamerton::configuration::CanonicalEntryRegistryBase<
          ParameterRegistryEntry> {
public:
  [[nodiscard]] const ParameterGenerationIdentity &
  generation_identity() const & noexcept {
    return generation_identity_;
  }
  [[nodiscard]] const ParameterGenerationIdentity &
  generation_identity() const && = delete;

  /** Exact immutable parameter bytes, independent of training freshness. */
  [[nodiscard]] const std::string &fingerprint_sha256() const & noexcept {
    return fingerprint_sha256_;
  }
  [[nodiscard]] const std::string &fingerprint_sha256() const && = delete;

private:
  friend class detail::ParameterRegistryBuilder;
  ParameterRegistry(std::vector<ParameterRegistryEntry> entries,
                    ParameterGenerationIdentity generation_identity,
                    std::string fingerprint_sha256);

  ParameterGenerationIdentity generation_identity_;
  std::string fingerprint_sha256_;
};

namespace detail {

/** Internal construction seam consumed by engine-family facade adapters. */
class ParameterRegistryBuilder final {
public:
  [[nodiscard]] static ParameterRegistryEntry
  entry(configuration::ParameterShapeDescriptor descriptor,
        std::vector<float> values);

  [[nodiscard]] static ParameterRegistry
  registry(std::vector<ParameterRegistryEntry> entries);

  /** Adopts a producer-authenticated generation after independently matching
   * exact bytes. */
  [[nodiscard]] static ParameterRegistry
  adopt_generation(ParameterRegistry registry,
                   ParameterGenerationIdentity generation,
                   std::string_view expected_fingerprint_sha256);
};

} // namespace detail

} // namespace kamerton::hip::engine
