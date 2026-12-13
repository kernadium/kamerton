#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kamerton/kokkos/backend/softmax_cross_entropy_forward.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::engine {

class InitializedEngine;
class GraphBackwardResult;
namespace detail {
class ForwardAuthority;
class GradientRegistryBuilder;
class GradientRegistryAuthorityAccess;
} // namespace detail

using GraphTarget =
    std::variant<backend::DeviceTensorView, backend::DeviceUInt32TensorView>;

using GraphOutputView =
    std::variant<backend::DeviceTensorView, backend::DeviceBFloat16TensorView>;
using GraphInputGradientStorage =
    std::variant<backend::DeviceFloatStorage, backend::DeviceBFloat16Storage>;

/** One successful prediction and its exact one-use graph authority. */
class GraphForwardResult final {
public:
  [[nodiscard]] GraphOutputView output() const;
  [[nodiscard]] const std::string &batch_identity() const & noexcept;
  [[nodiscard]] const std::string &batch_identity() const && = delete;
  [[nodiscard]] const ParameterGenerationIdentity &
  parameter_generation_identity() const & noexcept;
  [[nodiscard]] const ParameterGenerationIdentity &
  parameter_generation_identity() const && = delete;

private:
  friend std::vector<tensorpack::TensorRecord>
  dump_activation_cache(const InitializedEngine &engine,
                        const GraphForwardResult &forward_result);
  friend GraphForwardResult
  load_activation_cache(InitializedEngine &engine,
                        const tensorpack::TensorPack &pack,
                        const ParameterGenerationIdentity &generation,
                        std::string batch_identity);
  friend GraphForwardResult forward(InitializedEngine &engine,
                                    const backend::DeviceTensorView &input,
                                    std::string batch_identity);
  friend class InitializedEngine;
  friend class GraphBackwardResult;
  friend GraphBackwardResult backward(InitializedEngine &engine,
                                      const GraphForwardResult &forward_result,
                                      const GraphTarget &target,
                                      std::string_view batch_identity);

  explicit GraphForwardResult(
      std::shared_ptr<detail::ForwardAuthority> authority);

  std::shared_ptr<detail::ForwardAuthority> authority_;
};

/** One device-resident parameter gradient in canonical graph order. */
class GradientRegistryEntry final {
public:
  [[nodiscard]] const std::string &canonical_name() const & noexcept {
    return canonical_name_;
  }
  [[nodiscard]] const std::string &canonical_name() const && = delete;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const & noexcept {
    return shape_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const && = delete;
  [[nodiscard]] backend::DeviceTensorView view() const;

private:
  friend class detail::GradientRegistryBuilder;
  GradientRegistryEntry(std::string canonical_name,
                        backend::DeviceFloatStorage storage,
                        ::kamerton::configuration::TensorShape shape);

  std::string canonical_name_;
  backend::DeviceFloatStorage storage_;
  ::kamerton::configuration::TensorShape shape_;
};

/** Complete gradients bound to the source parameter generation. */
class GradientRegistry final
    : public ::kamerton::configuration::CanonicalEntryRegistryBase<
          GradientRegistryEntry> {
public:
  [[nodiscard]] const ParameterGenerationIdentity &
  source_parameter_generation_identity() const & noexcept {
    return source_generation_;
  }

private:
  friend class detail::GradientRegistryBuilder;
  friend class detail::GradientRegistryAuthorityAccess;
  GradientRegistry(std::vector<GradientRegistryEntry> entries,
                   ParameterGenerationIdentity source_generation,
                   std::string batch_identity,
                   configuration::ModelConfiguration producer_model);

  ParameterGenerationIdentity source_generation_;
  std::string batch_identity_;
  configuration::ModelConfiguration producer_model_;
};

namespace detail {

/** Internal gradient-registry interface for exact transaction freshness. */
class GradientRegistryAuthorityAccess final {
public:
  [[nodiscard]] static std::string_view
  batch_identity(const GradientRegistry &registry) noexcept;
  [[nodiscard]] static const configuration::ModelConfiguration &
  producer_model(const GradientRegistry &registry) noexcept;
};

} // namespace detail

/** Scalar loss, raw-input gradient, and complete parameter gradients. */
class GraphBackwardResult final
    : public ::kamerton::configuration::MoveOnlyOwnerBase {
public:
  [[nodiscard]] backend::DeviceTensorView loss() const;
  [[nodiscard]] GraphOutputView input_gradient() const;
  [[nodiscard]] const GradientRegistry &gradient_registry() const & noexcept {
    return gradient_registry_;
  }
  [[nodiscard]] const GradientRegistry &gradient_registry() const && = delete;

private:
  friend GraphBackwardResult backward(InitializedEngine &engine,
                                      const GraphForwardResult &forward_result,
                                      const GraphTarget &target,
                                      std::string_view batch_identity);

  GraphBackwardResult(
      backend::DeviceFloatStorage loss,
      GraphInputGradientStorage input_gradient,
      ::kamerton::configuration::TensorShape input_gradient_shape,
      GradientRegistry gradient_registry);
  backend::DeviceFloatStorage loss_;
  GraphInputGradientStorage input_gradient_;
  ::kamerton::configuration::TensorShape input_gradient_shape_;
  GradientRegistry gradient_registry_;
};

[[nodiscard]] GraphForwardResult forward(InitializedEngine &engine,
                                         const backend::DeviceTensorView &input,
                                         std::string batch_identity);

[[nodiscard]] GraphBackwardResult
backward(InitializedEngine &engine, const GraphForwardResult &forward_result,
         const GraphTarget &target, std::string_view batch_identity);

} // namespace kamerton::kokkos::engine
