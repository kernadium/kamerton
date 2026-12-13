#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "kamerton/tensorpack/serialization.hpp"
#include "residual_graph_forward_internal.hpp"

namespace kamerton::hip::backend::detail::resident_inference_internal {

inline std::uint64_t capacity_add(std::uint64_t left, std::uint64_t right) {
  namespace wire = ::kamerton::tensorpack::serialization;
  try {
    return wire::checked_add(left, right);
  } catch (const wire::TensorPackFormatError &) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "resident weight capacity extent overflowed");
  }
}

inline std::uint64_t capacity_multiply(std::uint64_t count,
                                       std::uint64_t width) {
  namespace wire = ::kamerton::tensorpack::serialization;
  try {
    return wire::checked_multiply(count, width);
  } catch (const wire::TensorPackFormatError &) {
    throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                             "resident weight capacity extent overflowed");
  }
}

struct InferenceWeights final {
  detail::PreparedOutputProjectedResidualGraph graph;
  detail::DeviceComputeBuffer input_projection;
  std::vector<std::unique_ptr<detail::DeviceResidualBlockParameterStorage>>
      blocks;
  detail::DeviceComputeBuffer final_scale;
  detail::DeviceComputeBuffer output_projection;
  std::optional<detail::DeviceComputeBuffer> output_bias;
  std::uint64_t byte_count = 0U;

  InferenceWeights(detail::PreparedOutputProjectedResidualGraph prepared,
                   detail::DeviceContext &context)
      : graph(std::move(prepared)),
        input_projection(graph.graph.graph.projection.weight.size(),
                         context.compute_storage()),
        final_scale(graph.graph.final_normalization.scale.size(),
                    context.compute_storage()),
        output_projection(graph.output_projection.weight.size(),
                          context.compute_storage()) {
    input_projection.upload(graph.graph.graph.projection.weight,
                            context.stream());
    final_scale.upload(graph.graph.final_normalization.scale, context.stream());
    output_projection.upload(graph.output_projection.weight, context.stream());

    upload_blocks(context);
    upload_bias(context);
    context.synchronize();
    byte_count += input_projection.resident_byte_count() +
                  final_scale.resident_byte_count() +
                  output_projection.resident_byte_count();
    if (output_bias.has_value()) {
      byte_count += output_bias->resident_byte_count();
    }
    detail::release_output_only_staging(graph);
  }

  void upload_blocks(detail::DeviceContext &context) {
    for (const auto &block : graph.graph.graph.graph.parameters) {
      auto storage =
          std::make_unique<detail::DeviceResidualBlockParameterStorage>(
              block, context);
      storage->upload(block, context);
      byte_count += storage->resident_byte_count();
      blocks.push_back(std::move(storage));
    }
  }

  void upload_bias(detail::DeviceContext &context) {
    if (graph.output_projection.bias.has_value()) {
      output_bias.emplace(graph.output_projection.bias->size(),
                          context.compute_storage());
      output_bias->upload(*graph.output_projection.bias, context.stream());
    }
  }
};

struct InferenceScratch final {
  detail::DeviceComputeBuffer input;
  detail::DeviceComputeBuffer projected;
  detail::DeviceComputeBuffer normalized;
  detail::DeviceComputeBuffer output;
  std::optional<detail::DeviceComputeBuffer> biased;
  detail::DeviceBuffer<std::uint32_t> status{1U};
  std::vector<std::unique_ptr<detail::OutputOnlyBlockBuffers>> blocks;
  std::vector<float> input_staging;
  // Host-only download scratch, never borrowed by a published output tensor.
  std::vector<std::uint16_t> publication_codes;

  InferenceScratch(const detail::PreparedOutputProjectedResidualGraph &graph,
                   detail::ComputeStorage storage)
      : input(
            detail::native_extent(graph.graph.graph.projection.input_descriptor
                                      .storage_extent_elements(),
                                  "resident input"),
            storage),
        projected(static_cast<std::size_t>(graph.output_projection.rows) *
                      graph.output_projection.model_width,
                  storage),
        normalized(projected.size(), storage),
        output(static_cast<std::size_t>(graph.output_projection.rows) *
                   graph.output_projection.output_width,
               graph.output_projection.bias_descriptor.has_value()
                   ? detail::ComputeStorage::binary32
                   : storage),
        input_staging(input.size()),
        publication_codes(
            storage == detail::ComputeStorage::bfloat16 ? output.size() : 0U) {
    input.prepare_upload_storage();
    if (graph.output_projection.bias_descriptor.has_value()) {
      biased.emplace(output.size(), storage);
    }
    for (const auto &dimensions : graph.graph.graph.graph.dimensions) {
      blocks.push_back(std::make_unique<detail::OutputOnlyBlockBuffers>(
          dimensions, storage));
    }
  }
};

} // namespace kamerton::hip::backend::detail::resident_inference_internal
