#pragma once

#include <exception>
#include <string>
#include <variant>
#include <vector>

#include "../compute/compute_parameters.hpp"
#include "../engine_internal.hpp"
#include "../residual_swiglu_block/residual_swiglu_block_forward.hpp"
#include "graph_tensor_view.hpp"
#include "kamerton/kokkos/backend/dense_forward.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "kamerton/kokkos/engine/graph.hpp"

namespace kamerton::kokkos::engine::detail {

[[nodiscard]] std::string block_prefix(std::size_t block_number);

template <backend::DeviceComputeElement Element>
struct BlockForwardState final {
  BlockForwardState(
      std::size_t block_number,
      backend::BasicDeviceTensorView<Element> residual_stream,
      BasicResidualSwiGluBlockForwardResult<Element> operation_results);

  std::size_t block_number;
  backend::BasicDeviceTensorView<Element> residual_stream;
  BasicResidualSwiGluBlockForwardResult<Element> operation_results;
};

template <backend::DeviceComputeElement Element>
using OutputProjection =
    std::variant<backend::BasicDeviceMatrixMultiplicationResult<Element>,
                 backend::BasicDeviceDenseForwardResult<Element>>;

template <backend::DeviceComputeElement Element> struct ForwardState final {
  ForwardState(
      ParameterGenerationIdentity generation_identity,
      std::string batch_identity,
      std::unique_ptr<backend::DeviceStorage<Element>> input_owner,
      backend::BasicDeviceTensorView<Element> input,
      ComputeParameterRegistry<Element> parameters,
      std::unique_ptr<backend::BasicDeviceMatrixMultiplicationResult<Element>>
          input_projection,
      std::vector<BlockForwardState<Element>> blocks,
      backend::BasicDeviceRmsNormForwardResult<Element> final_normalization,
      OutputProjection<Element> output_projection);

  ParameterGenerationIdentity generation_identity;
  std::string batch_identity;
  std::unique_ptr<backend::DeviceStorage<Element>> input_owner;
  backend::BasicDeviceTensorView<Element> input;
  ComputeParameterRegistry<Element> parameters;
  std::unique_ptr<backend::BasicDeviceMatrixMultiplicationResult<Element>>
      input_projection;
  std::vector<BlockForwardState<Element>> blocks;
  backend::BasicDeviceRmsNormForwardResult<Element> final_normalization;
  OutputProjection<Element> output_projection;
};

using RetainedForwardState =
    std::variant<ForwardState<float>, ForwardState<backend::DeviceBFloat16>>;

class ForwardAuthority final {
private:
  template <typename Visitor>
  [[nodiscard]] decltype(auto)
  visit_retained_state(const Visitor &visitor) const noexcept {
    if (const auto *state = std::get_if<ForwardState<float>>(&state_)) {
      return visitor(*state);
    }
    if (const auto *state =
            std::get_if<ForwardState<backend::DeviceBFloat16>>(&state_)) {
      return visitor(*state);
    }
    std::terminate();
  }

public:
  explicit ForwardAuthority(RetainedForwardState state);

  [[nodiscard]] const ParameterGenerationIdentity &
  generation_identity() const noexcept {
    return visit_retained_state(
        [](const auto &state) -> const ParameterGenerationIdentity & {
          return state.generation_identity;
        });
  }
  [[nodiscard]] const std::string &batch_identity() const noexcept {
    return visit_retained_state([](const auto &state) -> const std::string & {
      return state.batch_identity;
    });
  }
  [[nodiscard]] const RetainedForwardState &state() const noexcept {
    return state_;
  }
  [[nodiscard]] RetainedForwardState &state_for_backward() noexcept {
    return state_;
  }

private:
  RetainedForwardState state_;
};

template <typename BuildForwardState>
[[nodiscard]] std::shared_ptr<ForwardAuthority>
install_retained_forward_authority(
    std::shared_ptr<ForwardAuthority> &target_authority,
    configuration::NumericDataType compute_type,
    BuildForwardState build_forward_state) {
  return install_forward_authority<ForwardAuthority>(
      target_authority, compute_type,
      [&]<backend::DeviceComputeElement Element>(
          std::type_identity<Element> tag) {
        return RetainedForwardState(build_forward_state(tag));
      });
}

class GradientRegistryBuilder final {
public:
  [[nodiscard]] static GradientRegistryEntry
  entry(std::string canonical_name, backend::DeviceFloatStorage storage,
        ::kamerton::configuration::TensorShape shape);
  [[nodiscard]] static GradientRegistry
  registry(std::vector<GradientRegistryEntry> entries,
           ParameterGenerationIdentity source_generation,
           std::string batch_identity,
           configuration::ModelConfiguration producer_model);
};

} // namespace kamerton::kokkos::engine::detail
