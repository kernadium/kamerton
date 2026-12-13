#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"

namespace kamerton::tensorpack {
class TensorPack;
}

namespace kamerton::hip::engine {
namespace detail {
class GradientRegistryBuilder;
}

/** One immutable binary32 parameter gradient. */
class GradientRegistryEntry final {
public:
  [[nodiscard]] const std::string &canonical_name() const & noexcept {
    return canonical_name_;
  }
  [[nodiscard]] const std::string &canonical_name() const && = delete;
  [[nodiscard]] const dtypes::OwnedTensor<float> &tensor() const & noexcept {
    return tensor_;
  }
  [[nodiscard]] const dtypes::OwnedTensor<float> &tensor() const && = delete;

private:
  friend class detail::GradientRegistryBuilder;
  GradientRegistryEntry(std::string canonical_name,
                        dtypes::OwnedTensor<float> tensor);

  std::string canonical_name_;
  dtypes::OwnedTensor<float> tensor_;
};

/** Complete immutable gradients in exact parameter-registry order. */
class GradientRegistry final
    : public ::kamerton::configuration::CanonicalEntryRegistryBase<
          GradientRegistryEntry> {
public:
  [[nodiscard]] const ParameterGenerationIdentity &
  source_parameter_generation_identity() const & noexcept {
    return source_parameter_generation_identity_;
  }
  [[nodiscard]] const ParameterGenerationIdentity &
  source_parameter_generation_identity() const && = delete;

private:
  friend class detail::GradientRegistryBuilder;
  GradientRegistry(
      std::vector<GradientRegistryEntry> entries,
      ParameterGenerationIdentity source_parameter_generation_identity);

  ParameterGenerationIdentity source_parameter_generation_identity_;
};

/** Restores complete finite FP32 gradients from an already authenticated
 * TensorPack. The caller has adopted the snapshot's independently checked
 * source generation into parameters; no incomplete registry is published. */
[[nodiscard]] GradientRegistry
load_gradient_state(const ParameterRegistry &parameters,
                    const tensorpack::TensorPack &pack);

} // namespace kamerton::hip::engine
