#include "graph_internal.hpp"
#include "graph_output_projection.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <utility>
#include <variant>

#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {

std::string block_prefix(std::size_t block_number) {
  return ::kamerton::configuration::format_graph_block_prefix(block_number, [] {
    return EngineError(EngineErrorCode::parameter_plan_mismatch,
                       "block number is outside GRAPH-001");
  });
}

template <backend::DeviceComputeElement Element>
BlockForwardState<Element>::BlockForwardState(
    std::size_t block_number_value,
    backend::BasicDeviceTensorView<Element> residual_stream_value,
    BasicResidualSwiGluBlockForwardResult<Element> operation_results_value)
    : block_number(block_number_value),
      residual_stream(std::move(residual_stream_value)),
      operation_results(std::move(operation_results_value)) {}

template <backend::DeviceComputeElement Element>
ForwardState<Element>::ForwardState(
    ParameterGenerationIdentity generation_identity_value,
    std::string batch_identity_value,
    std::unique_ptr<backend::DeviceStorage<Element>> input_owner_value,
    backend::BasicDeviceTensorView<Element> input_value,
    ComputeParameterRegistry<Element> parameters_value,
    std::unique_ptr<backend::BasicDeviceMatrixMultiplicationResult<Element>>
        input_projection_value,
    std::vector<BlockForwardState<Element>> blocks_value,
    backend::BasicDeviceRmsNormForwardResult<Element> final_normalization_value,
    OutputProjection<Element> output_projection_value)
    : generation_identity(std::move(generation_identity_value)),
      batch_identity(std::move(batch_identity_value)),
      input_owner(std::move(input_owner_value)), input(std::move(input_value)),
      parameters(std::move(parameters_value)),
      input_projection(std::move(input_projection_value)),
      blocks(std::move(blocks_value)),
      final_normalization(std::move(final_normalization_value)),
      output_projection(std::move(output_projection_value)) {}

template struct BlockForwardState<float>;
template struct BlockForwardState<backend::DeviceBFloat16>;
template struct ForwardState<float>;
template struct ForwardState<backend::DeviceBFloat16>;

ForwardAuthority::ForwardAuthority(RetainedForwardState state)
    : state_(std::move(state)) {}

GradientRegistryEntry
GradientRegistryBuilder::entry(std::string canonical_name,
                               backend::DeviceFloatStorage storage,
                               ::kamerton::configuration::TensorShape shape) {
  return GradientRegistryEntry(std::move(canonical_name), std::move(storage),
                               shape);
}

GradientRegistry GradientRegistryBuilder::registry(
    std::vector<GradientRegistryEntry> entries,
    ParameterGenerationIdentity source_generation, std::string batch_identity,
    configuration::ModelConfiguration producer_model) {
  return GradientRegistry(std::move(entries), std::move(source_generation),
                          std::move(batch_identity), producer_model);
}

std::string_view GradientRegistryAuthorityAccess::batch_identity(
    const GradientRegistry &registry) noexcept {
  return registry.batch_identity_;
}

const configuration::ModelConfiguration &
GradientRegistryAuthorityAccess::producer_model(
    const GradientRegistry &registry) noexcept {
  return registry.producer_model_;
}

} // namespace kamerton::kokkos::engine::detail

namespace kamerton::kokkos::engine {

GraphForwardResult::GraphForwardResult(
    std::shared_ptr<detail::ForwardAuthority> authority)
    : authority_(std::move(authority)) {}

GraphOutputView GraphForwardResult::output() const {
  return std::visit(
      [](const auto &state) -> GraphOutputView {
        return detail::output_view(state.output_projection);
      },
      authority_->state());
}

const std::string &GraphForwardResult::batch_identity() const & noexcept {
  return authority_->batch_identity();
}

const ParameterGenerationIdentity &
GraphForwardResult::parameter_generation_identity() const & noexcept {
  return authority_->generation_identity();
}

GradientRegistryEntry::GradientRegistryEntry(
    std::string canonical_name, backend::DeviceFloatStorage storage,
    ::kamerton::configuration::TensorShape shape)
    : canonical_name_(std::move(canonical_name)), storage_(std::move(storage)),
      shape_(shape) {
  if (shape_.checked_element_count() != storage_.extent(0)) {
    throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                      "gradient shape and device extent differ");
  }
}

backend::DeviceTensorView GradientRegistryEntry::view() const {
  return detail::canonical_view(storage_, shape_);
}

GradientRegistry::GradientRegistry(
    std::vector<GradientRegistryEntry> entries,
    ParameterGenerationIdentity source_generation, std::string batch_identity,
    configuration::ModelConfiguration producer_model)
    : CanonicalEntryRegistryBase(std::move(entries)),
      source_generation_(std::move(source_generation)),
      batch_identity_(std::move(batch_identity)),
      producer_model_(producer_model) {}

GraphBackwardResult::GraphBackwardResult(
    backend::DeviceFloatStorage loss, GraphInputGradientStorage input_gradient,
    ::kamerton::configuration::TensorShape input_gradient_shape,
    GradientRegistry gradient_registry)
    : loss_(std::move(loss)), input_gradient_(std::move(input_gradient)),
      input_gradient_shape_(input_gradient_shape),
      gradient_registry_(std::move(gradient_registry)) {
  const auto input_extent = std::visit(
      [](const auto &storage) { return storage.extent(0); }, input_gradient_);
  if (loss_.extent(0) != 1U ||
      input_gradient_shape_.checked_element_count() != input_extent) {
    throw EngineError(EngineErrorCode::gradient_inventory_mismatch,
                      "backward result has an invalid device extent");
  }
}

backend::DeviceTensorView GraphBackwardResult::loss() const {
  return detail::canonical_view(loss_, ::kamerton::configuration::TensorShape(
                                           std::array<std::uint64_t, 0U>{}));
}

GraphOutputView GraphBackwardResult::input_gradient() const {
  return std::visit(
      [&](const auto &storage) -> GraphOutputView {
        return detail::canonical_view(storage, input_gradient_shape_);
      },
      input_gradient_);
}

} // namespace kamerton::kokkos::engine
