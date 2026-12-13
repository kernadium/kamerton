#include "kamerton/kokkos/engine/activation_cache.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <bit>
#include <type_traits>
#include <utility>

#include "../../backend/device_storage/device_tensor_internal.hpp"
#include "../engine_internal.hpp"
#include "../graph/graph_internal.hpp"
#include "../state/state_internal.hpp"
#include "activation_cache_internal.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::engine {
namespace shared_tensorpack = ::kamerton::kokkos::tensorpack;
namespace wire = ::kamerton::tensorpack::serialization;
using namespace detail::state_internal;

namespace detail {
std::string cache_block_prefix(std::size_t index) {
  return ::kamerton::configuration::format_graph_block_prefix(index, [] {
    return EngineError(EngineErrorCode::parameter_plan_mismatch,
                       "cache block number exceeds GRAPH-001");
  });
}

template <backend::DeviceComputeElement Element>
std::vector<Element>
capture_view(const backend::BasicDeviceTensorView<Element> &view) {
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view.storage());
  const auto layout = backend::detail::make_device_layout(view.descriptor());
  const auto count = native_extent(
      view.descriptor().shape().checked_element_count(), "cache tensor");
  std::vector<Element> values;
  values.reserve(count);
  for (std::size_t index = 0U; index < count; ++index) {
    const Element value =
        host(native_extent(layout.storage_index(index), "cache storage index"));
    if (!std::isfinite(backend::detail::compute_value(value))) {
      throw backend::DeviceError(
          backend::DeviceErrorCode::non_finite,
          "activation snapshot contains a nonfinite value");
    }
    values.push_back(value);
  }
  return values;
}

template <backend::DeviceComputeElement Element>
tensorpack::TensorRecord
capture_tensor_record(std::string name,
                      const backend::BasicDeviceTensorView<Element> &view) {
  const auto values = capture_view(view);
  const auto bytes = checked_multiply(values.size(), sizeof(Element));
  std::vector<std::byte> payload(
      native_extent(bytes, "captured tensor payload"));
  std::size_t offset = 0U;
  for (const auto value : values) {
    if constexpr (std::is_same_v<Element, float>) {
      wire::write_unsigned(payload, offset, std::bit_cast<std::uint32_t>(value),
                           sizeof(Element));
    } else {
      wire::write_unsigned(payload, offset, std::bit_cast<std::uint16_t>(value),
                           sizeof(Element));
    }
  }
  const auto &shape = view.descriptor().shape();
  return {
      std::move(name),
      view.descriptor().element_data_type(),
      {shape.dimensions().begin(), shape.dimensions().end()},
      std::move(payload),
  };
}

template std::vector<float> capture_view(const backend::DeviceTensorView &);
template std::vector<backend::DeviceBFloat16>
capture_view(const backend::DeviceBFloat16TensorView &);
template tensorpack::TensorRecord
capture_tensor_record(std::string, const backend::DeviceTensorView &);
template tensorpack::TensorRecord
capture_tensor_record(std::string, const backend::DeviceBFloat16TensorView &);

} // namespace detail
namespace {
using detail::cache_block_prefix;
template <backend::DeviceComputeElement Element>
void append_cache_tensor(std::vector<shared_tensorpack::TensorRecord> &records,
                         std::string name,
                         const backend::BasicDeviceTensorView<Element> &view) {
  records.push_back(detail::capture_tensor_record(std::move(name), view));
}

template <backend::DeviceComputeElement Element>
void append_cache_normalization(
    std::vector<shared_tensorpack::TensorRecord> &records,
    const std::string &prefix,
    const backend::BasicDeviceRmsNormForwardResult<Element> &result) {
  append_cache_tensor(
      records, prefix + ".normalized",
      detail::canonical_view(result.normalized(), result.normalized_shape()));
  append_cache_tensor(
      records, prefix + ".mean_square",
      detail::canonical_view(result.mean_square(), result.mean_square_shape()));
  append_cache_tensor(
      records, prefix + ".inverse_root_mean_square",
      detail::canonical_view(result.inverse_root_mean_square(),
                             result.inverse_root_mean_square_shape()));
}

template <backend::DeviceComputeElement Element>
void append_cache_block(std::vector<shared_tensorpack::TensorRecord> &records,
                        const detail::BlockForwardState<Element> &block) {
  const auto prefix = cache_block_prefix(block.block_number);
  const auto &result = block.operation_results;
  if (!result.gated_activation_result().backward_cache().available()) {
    throw EngineError(EngineErrorCode::stale_or_missing_activation_cache,
                      "a consumed block cannot become a fresh snapshot");
  }
  append_cache_normalization(records, prefix + "normalization",
                             result.normalization_result());
  append_cache_tensor(
      records, prefix + "up_projection",
      detail::canonical_view(result.up_projection_result().result(),
                             result.up_projection_result().shape()));
  append_cache_tensor(
      records, prefix + "gate_projection",
      detail::canonical_view(result.gate_projection_result().result(),
                             result.gate_projection_result().shape()));
  append_cache_tensor(
      records, prefix + "gated_activation",
      detail::canonical_view(
          result.gated_activation_result().outputs().gated_activation,
          result.gated_activation_result().outputs().gated_activation_shape));
  append_cache_tensor(
      records, prefix + "down_projection",
      detail::canonical_view(result.down_projection_result().result(),
                             result.down_projection_result().shape()));
  append_cache_tensor(
      records, prefix + "residual_stream",
      detail::canonical_view(
          result.residual_result().next_residual_stream(),
          result.residual_result().next_residual_stream_shape()));
}

template <backend::DeviceComputeElement Element>
std::vector<shared_tensorpack::TensorRecord>
cache_records(const detail::ForwardState<Element> &state) {
  std::vector<shared_tensorpack::TensorRecord> records;
  for (const auto &parameter : state.parameters.entries()) {
    append_cache_tensor(records, "parameters." + parameter.canonical_name(),
                        parameter.view());
  }
  append_cache_tensor(records, "input", state.input);
  append_cache_tensor(records, "input_projection",
                      detail::canonical_view(state.input_projection->result(),
                                             state.input_projection->shape()));
  for (const auto &block : state.blocks) {
    append_cache_block(records, block);
  }
  append_cache_normalization(records, "final_normalization",
                             state.final_normalization);
  std::visit(
      [&](const auto &result) {
        using Result = std::remove_cvref_t<decltype(result)>;
        if constexpr (std::is_same_v<
                          Result,
                          backend::BasicDeviceMatrixMultiplicationResult<
                              Element>>) {
          append_cache_tensor(
              records, "output",
              detail::canonical_view(result.result(), result.shape()));
        } else {
          append_cache_tensor(
              records, "output",
              detail::canonical_view(result.values(), result.shape()));
        }
      },
      state.output_projection);
  std::ranges::sort(records, wire::unsigned_utf8_less,
                    &shared_tensorpack::TensorRecord::name);
  return records;
}

} // namespace
shared_tensorpack::ResourceBudget activation_cache_resource_budget(
    const configuration::ModelConfiguration &model,
    const configuration::WorkloadConfiguration &workload) {
  return ::kamerton::tensorpack::activation_cache_resource_budget<
      EngineError, EngineErrorCode::resource_budget_overflow>(
      ::kamerton::configuration::activation_cache_plan_bounds(model, workload,
                                                              8U),
      "activation cache record count exceeds TensorPack width", checked_add,
      checked_multiply);
}

std::vector<shared_tensorpack::TensorRecord>
dump_activation_cache(const InitializedEngine &engine,
                      const GraphForwardResult &forward_result) {
  if (!forward_result.authority_ ||
      forward_result.authority_ != engine.forward_authority_ ||
      forward_result.parameter_generation_identity() !=
          engine.parameter_generation_identity()) {
    throw EngineError(
        EngineErrorCode::stale_or_missing_activation_cache,
        "only the exact outstanding source cache can be captured");
  }
  return detail::engine_allocation_boundary("Kokkos activation snapshot", [&] {
    return std::visit([](const auto &state) { return cache_records(state); },
                      forward_result.authority_->state());
  });
}

} // namespace kamerton::kokkos::engine
