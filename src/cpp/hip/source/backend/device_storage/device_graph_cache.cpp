#include "device_graph_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>

#include "../graph_loss/graph_loss_forward_state.hpp"
#include "../hip_device/hip_device_validation.hpp"

namespace kamerton::hip::backend::detail {

std::vector<DeviceGraphCacheCodec::Store> DeviceGraphCacheCodec::stores(
    DeviceOutputProjectedResidualGraphForwardState &state) {
  auto &final = state.graph();
  auto &input = final.graph();
  auto &blocks = input.graph();
  if (input.input_descriptor_.view_class() !=
      contracts::TensorViewClass::contiguous_zero_offset_row_major) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "persisted device cache requires canonical input");
  }
  const ::kamerton::configuration::TensorShape rows(
      std::array<std::uint64_t, 1U>{state.rows()});
  const ::kamerton::configuration::TensorShape residual(
      std::array<std::uint64_t, 2U>{state.rows(), state.model_width()});
  const ::kamerton::configuration::TensorShape output(
      std::array<std::uint64_t, 2U>{state.rows(), state.output_width()});
  std::vector<Store> result{
      {.name = "input", .shape = input.input_shape(), .buffer = &input.input_},
      {
          .name = "input_projection",
          .shape = residual,
          .buffer = &input.projected_residual_,
      },
      {
          .name = "final_normalization.normalized",
          .shape = residual,
          .buffer = &final.normalized_,
      },
      {
          .name = "final_normalization.mean_square",
          .shape = rows,
          .buffer = &final.mean_square_,
      },
      {
          .name = "final_normalization.inverse_root_mean_square",
          .shape = rows,
          .buffer = &final.inverse_root_mean_square_,
      },
      {
          .name = "output",
          .shape = output,
          .buffer = state.biased_result_.has_value() ? &*state.biased_result_
                                                     : &state.matrix_result_,
      },
  };
  for (std::size_t index = 0U; index < blocks.block_count(); ++index) {
    auto &block = blocks.activation_cache(index);
    const auto ordinal = std::to_string(index);
    if (ordinal.size() > 8U) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "cache block ordinal exceeds graph grammar");
    }
    const auto prefix =
        "blocks." + std::string(8U - ordinal.size(), '0') + ordinal + ".";
    const auto append = [&](std::string_view suffix,
                            const ::kamerton::configuration::TensorShape &shape,
                            auto &buffer) {
      result.push_back({
          .name = prefix + std::string(suffix),
          .shape = shape,
          .buffer = &buffer,
      });
    };
    append("normalization.normalized", residual, block.normalized_);
    append("normalization.mean_square", rows, block.mean_square_);
    append("normalization.inverse_root_mean_square", rows,
           block.inverse_root_mean_square_);
    append("up_projection", block.dimensions_.intermediate_shape,
           block.up_projection_);
    append("gate_projection", block.dimensions_.intermediate_shape,
           block.gate_projection_);
    append("gated_activation", block.dimensions_.intermediate_shape,
           block.gated_activation_);
    append("residual_stream", residual, block.next_residual_stream_);
  }
  return result;
}

std::vector<DeviceGraphCacheCodec::Store>
DeviceGraphCacheCodec::parameter_stores(
    DeviceOutputProjectedResidualGraphForwardState &state) {
  auto &final = state.graph();
  auto &input = final.graph();
  auto &blocks = input.graph();
  std::vector<Store> result;
  const auto append = [&](std::string name, const auto &shape,
                          DeviceComputeBuffer &buffer, const auto &view) {
    bool contiguous = view.offset == 0U;
    if constexpr (requires { view.column_stride; }) {
      contiguous = contiguous && view.column_stride == 1U &&
                   view.row_stride == shape.dimension(1U);
    } else {
      contiguous = contiguous && view.stride == 1U;
    }
    if (!contiguous || shape.checked_element_count() != buffer.size()) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::invalid_extent,
          "persisted compute parameters require canonical physical storage");
    }
    result.push_back({
        .name = "parameters." + std::move(name),
        .shape = shape,
        .buffer = &buffer,
    });
  };
  append("input_projection.weight", input.weight_shape(), input.weight_,
         input.weight());
  append("final_normalization.normalization_scale",
         final.normalization_scale_descriptor_.shape(),
         final.normalization_scale_, final.normalization_scale());
  append("output_projection.weight", state.weight_descriptor_.shape(),
         state.weight_, state.weight());
  if (state.bias_.has_value()) {
    const auto bias = state.bias();
    if (!state.bias_descriptor_.has_value() || !bias.has_value()) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::invalid_extent,
          "persisted output bias requires its descriptor and compute view");
    }
    append("output_projection.bias", state.bias_descriptor_->shape(),
           *state.bias_, *bias);
  }
  for (std::size_t index = 0U; index < blocks.block_count(); ++index) {
    auto &parameters = *blocks.parameter_storage_[index];
    const auto &dimensions = blocks.activation_cache(index).dimensions();
    const auto ordinal = std::to_string(index);
    const auto prefix =
        "blocks." + std::string(8U - ordinal.size(), '0') + ordinal + ".";
    const auto shapes = block_parameter_shapes(dimensions);
    append(prefix + "normalization_scale", shapes.scale,
           parameters.normalization_scale_,
           parameters.views_.normalization_scale);
    append(prefix + "up_projection.weight", shapes.expansion,
           parameters.up_projection_weight_,
           parameters.views_.up_projection_weight);
    append(prefix + "gate_projection.weight", shapes.expansion,
           parameters.gate_projection_weight_,
           parameters.views_.gate_projection_weight);
    append(prefix + "down_projection.weight", shapes.contraction,
           parameters.down_projection_weight_,
           parameters.views_.down_projection_weight);
  }
  return result;
}

std::vector<tensorpack::TensorRecord> DeviceGraphCacheCodec::dump(
    DeviceOutputProjectedResidualGraphForwardState &state,
    DeviceContext &context, bool include_compute_parameters) {
  if (!state.belongs_to(context)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "device cache belongs to another execution context");
  }
  auto inventory = stores(state);
  if (include_compute_parameters) {
    const auto parameters = parameter_stores(state);
    inventory.insert(inventory.end(), parameters.begin(), parameters.end());
  }
  std::vector<std::vector<float>> values;
  values.reserve(inventory.size());
  // All destinations survive the single completion boundary, including on
  // ordinary success. No per-tensor synchronization or forward launch occurs.
  for (const auto &store : inventory) {
    values.emplace_back(store.size());
  }
  try {
    for (std::size_t index = 0U; index < inventory.size(); ++index) {
      inventory[index].download(values[index], context.stream());
    }
  } catch (...) {
    // Earlier queued copies still borrow the destinations on a later enqueue
    // failure. Drain them before the staging vectors can leave this scope.
    context.synchronize();
    throw;
  }
  context.synchronize();
  std::vector<tensorpack::TensorRecord> records;
  for (std::size_t index = 0U; index < inventory.size(); ++index) {
    require_finite(values[index]);
    if (inventory[index].storage() == ComputeStorage::bfloat16) {
      std::vector<dtypes::BFloat16> codes;
      codes.reserve(values[index].size());
      for (const auto value : values[index]) {
        codes.push_back(dtypes::BFloat16::from_bits(static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(value) >> 16U)));
      }
      records.push_back(tensorpack::tensor_record(
          inventory[index].name,
          dtypes::OwnedTensor<dtypes::BFloat16>(std::move(codes),
                                                inventory[index].shape)));
    } else {
      records.push_back(tensorpack::tensor_record(
          inventory[index].name,
          dtypes::OwnedTensor<float>(std::move(values[index]),
                                     inventory[index].shape)));
    }
  }
  std::ranges::sort(records,
                    ::kamerton::tensorpack::serialization::unsigned_utf8_less,
                    &tensorpack::TensorRecord::name);
  return records;
}

void DeviceGraphCacheCodec::restore(
    DeviceOutputProjectedResidualGraphForwardState &state,
    const tensorpack::TensorPack &cache, DeviceContext &context) {
  if (!state.belongs_to(context)) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "device cache belongs to another execution context");
  }
  namespace wire = ::kamerton::tensorpack::serialization;
  const auto inventory = stores(state);
  std::vector<std::vector<float>> values;
  values.reserve(inventory.size());
  // Decode the complete retained inventory before the first device mutation.
  // TensorPack has already validated container extents and checksums.
  for (const auto &store : inventory) {
    const auto *record = cache.find(store.name);
    if (record == nullptr ||
        record->element_data_type() !=
            (store.storage() == ComputeStorage::bfloat16
                 ? dtypes::ElementDataType::bfloat16
                 : dtypes::ElementDataType::binary32) ||
        !std::ranges::equal(record->shape(), store.shape.dimensions()) ||
        record->element_count() != store.size()) {
      throw DeviceBackendError(
          DeviceBackendErrorCode::stale_or_missing_activation_cache,
          "device cache inventory differs from the admitted graph");
    }
    auto &tensor = values.emplace_back();
    tensor.reserve(store.size());
    std::size_t offset = 0U;
    while (offset < record->payload().size()) {
      const auto bits = static_cast<std::uint32_t>(wire::read_unsigned(
          record->payload(), offset,
          store.storage() == ComputeStorage::bfloat16 ? 2U : sizeof(float)));
      tensor.push_back(std::bit_cast<float>(
          store.storage() == ComputeStorage::bfloat16 ? bits << 16U : bits));
    }
    require_finite(tensor);
  }
  try {
    for (std::size_t index = 0U; index < inventory.size(); ++index) {
      inventory[index].upload(values[index], context.stream());
    }
  } catch (...) {
    context.synchronize();
    throw;
  }
  context.synchronize();
}

} // namespace kamerton::hip::backend::detail

namespace kamerton::hip::backend {
namespace {

template <typename State>
[[nodiscard]] State &retained_state(const std::unique_ptr<State> &state) {
  if (!state) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::stale_or_missing_activation_cache,
        "cannot export an absent device graph cache");
  }
  return *state;
}

} // namespace

std::vector<tensorpack::TensorRecord> HipDeviceExecutor::dump_graph_cache(
    DeviceOutputProjectedResidualGraphForwardResult &forward_result,
    bool include_compute_parameters) {
  return detail::DeviceGraphCacheCodec::dump(
      retained_state(forward_result.retained_state()), context(),
      include_compute_parameters);
}

std::vector<tensorpack::TensorRecord> HipDeviceExecutor::dump_graph_cache(
    DeviceGraphLossForwardResult &forward_result,
    bool include_compute_parameters) {
  return detail::DeviceGraphCacheCodec::dump(
      retained_state(forward_result.retained_state()).graph(), context(),
      include_compute_parameters);
}

} // namespace kamerton::hip::backend
