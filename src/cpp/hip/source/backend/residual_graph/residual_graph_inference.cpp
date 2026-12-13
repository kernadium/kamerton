#include "../hip_device/hip_execution_routes.hpp"

#include "residual_graph_inference.hpp"
#include "residual_graph_inference_storage.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "residual_graph_forward_internal.hpp"

namespace kamerton::hip::backend {
namespace {

namespace detail = ::kamerton::hip::backend::detail;
using detail::resident_inference_internal::capacity_add;
using detail::resident_inference_internal::capacity_multiply;

struct ScratchCapacity final {
  std::uint64_t host;
  std::uint64_t device;
};
ScratchCapacity known_scratch_capacity(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    detail::ComputeStorage storage);

std::uint64_t require_weight_capacity(
    const DeviceOutputProjectedResidualGraphForwardRequest &graph,
    const detail::DeviceContext &context,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit,
    std::uint64_t workspace_bytes = 0U) {
  // Initial admission precedes copies; repeated admission includes queried
  // workspace before its reservation. Descriptor extents are admitted borrows.
  const auto extent = [](const auto &view) {
    return view.descriptor().storage_extent_elements();
  };
  auto elements =
      capacity_add(extent(graph.graph.graph.input_projection_weight),
                   extent(graph.graph.final_normalization_scale));
  elements = capacity_add(elements, extent(graph.output_projection_weight));
  if (graph.output_projection_bias.has_value()) {
    elements = capacity_add(elements, extent(*graph.output_projection_bias));
  }
  const auto &blocks = graph.graph.graph.blocks;
  for (const auto &block : blocks) {
    elements = capacity_add(elements, extent(block.normalization_scale));
    elements = capacity_add(elements, extent(block.up_projection_weight));
    elements = capacity_add(elements, extent(block.gate_projection_weight));
    elements = capacity_add(elements, extent(block.down_projection_weight));
  }
  const auto compute_width =
      context.compute_storage() == detail::ComputeStorage::bfloat16
          ? sizeof(std::uint16_t)
          : sizeof(float);
  auto device_bytes = capacity_multiply(elements, compute_width);
  if (context.compute_storage() == detail::ComputeStorage::bfloat16) {
    const auto parameter_count =
        capacity_add(capacity_add(3U, capacity_multiply(blocks.size(), 4U)),
                     graph.output_projection_bias.has_value() ? 1U : 0U);
    // The actual DeviceComputeBuffer keeps its FP32 conversion staging and
    // uint32 status allocations alongside the materialized BF16 values.
    device_bytes =
        capacity_add(device_bytes, capacity_multiply(elements, sizeof(float)));
    device_bytes =
        capacity_add(device_bytes,
                     capacity_multiply(parameter_count, sizeof(std::uint32_t)));
  }
  auto staged_host_bytes = capacity_add(
      capacity_multiply(capacity_add(elements, extent(graph.graph.graph.input)),
                        sizeof(float)),
      capacity_multiply(blocks.size(),
                        sizeof(detail::StagedResidualBlockParameters)));
  const auto scratch = known_scratch_capacity(graph, context.compute_storage());
  auto resident_host_bytes = capacity_add(
      scratch.host,
      capacity_multiply(blocks.size(),
                        sizeof(detail::StagedResidualBlockParameters)));
  if (context.is_integrated()) {
    staged_host_bytes = capacity_add(staged_host_bytes, device_bytes);
    resident_host_bytes =
        capacity_add(resident_host_bytes,
                     capacity_add(capacity_add(device_bytes, scratch.device),
                                  workspace_bytes));
  }
  // Staged host weights are released before forward scratch is prepared.
  // Compare actual lifecycle peaks rather than summing noncoexistent copies.
  const auto host_bytes = std::max(staged_host_bytes, resident_host_bytes);
  device_bytes =
      capacity_add(capacity_add(device_bytes, scratch.device), workspace_bytes);
  engine::capacity::require_known_materialization(host_bytes, host_limit,
                                                  "resident inference weights");
  if (!context.is_integrated() && context.total_memory_bytes() != 0U) {
    engine::capacity::require_known_materialization(
        device_bytes,
        engine::capacity::MaterializationLimit{
            .bytes = context.total_memory_bytes(),
            .source = "runtime_query:hipDeviceProp.totalGlobalMem",
        },
        "resident inference device weights");
  }
  return host_bytes;
}

using detail::resident_inference_internal::InferenceScratch;
using detail::resident_inference_internal::InferenceWeights;

void prepare_inference_products(const InferenceWeights &weights,
                                InferenceScratch &scratch,
                                const detail::DeviceContext &context) {
  if (context.compute_storage() != detail::ComputeStorage::bfloat16) {
    return;
  }
  // This is layout preparation only: vendor descriptors/selection/workspace,
  // without launching any numerical program or reading scratch values.
  const auto prepare_projection = [&](detail::DeviceMatrixView input,
                                      detail::DeviceMatrixView weight,
                                      detail::ProjectionDimensions dimensions,
                                      detail::DeviceComputeBuffer &output) {
    detail::prepare_resident_bf16_matrix_product(
        input, detail::transpose_device_matrix_view(weight), output.data(),
        dimensions.rows, dimensions.output_width, dimensions.input_width,
        context);
  };
  const auto &projection = weights.graph.graph.graph.projection;
  prepare_projection(
      detail::project_device_matrix_view(scratch.input.data(),
                                         projection.input_descriptor),
      detail::project_device_matrix_view(weights.input_projection.data(),
                                         projection.weight_descriptor),
      {
          .rows = projection.rows,
          .input_width = projection.input_width,
          .output_width = projection.model_width,
      },
      scratch.projected);
  const auto &graph = weights.graph.graph.graph.graph;
  for (std::size_t index = 0U; index < weights.blocks.size(); ++index) {
    const auto &dimensions = graph.dimensions[index];
    const auto parameters = weights.blocks[index]->views();
    auto &buffers = *scratch.blocks[index];
    const auto normalized =
        detail::contiguous_matrix(buffers.normalized, dimensions.model_width);
    const detail::ProjectionDimensions expansion{
        .rows = dimensions.rows,
        .input_width = dimensions.model_width,
        .output_width = dimensions.intermediate_width,
    };
    prepare_projection(normalized, parameters.up_projection_weight, expansion,
                       buffers.up);
    prepare_projection(normalized, parameters.gate_projection_weight, expansion,
                       buffers.gate);
    prepare_projection(detail::contiguous_matrix(buffers.activation,
                                                 dimensions.intermediate_width),
                       parameters.down_projection_weight,
                       {
                           .rows = dimensions.rows,
                           .input_width = dimensions.intermediate_width,
                           .output_width = dimensions.model_width,
                       },
                       buffers.next);
  }
  const auto &head = weights.graph.output_projection;
  prepare_projection(
      detail::contiguous_matrix(scratch.normalized, head.model_width),
      detail::project_device_matrix_view(weights.output_projection.data(),
                                         head.weight_descriptor),
      {
          .rows = head.rows,
          .input_width = head.model_width,
          .output_width = head.output_width,
      },
      scratch.output);
}

ScratchCapacity known_scratch_capacity(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    detail::ComputeStorage storage) {
  const auto &input = request.graph.graph.input.descriptor();
  const auto &head = request.output_projection_weight.descriptor();
  kernels::detail::require_rank(input, 2U, "resident input");
  kernels::detail::require_rank(head, 2U, "resident output projection");
  const auto rows = input.shape().dimension(0U);
  const auto width = head.shape().dimension(1U);
  const auto output = capacity_multiply(rows, head.shape().dimension(0U));
  const auto residual = capacity_multiply(rows, width);
  auto elements = capacity_add(input.storage_extent_elements(),
                               capacity_multiply(residual, 2U));
  for (const auto &block : request.graph.graph.blocks) {
    kernels::detail::require_rank(block.up_projection_weight.descriptor(), 2U,
                                  "resident up projection");
    const auto intermediate = capacity_multiply(
        rows, block.up_projection_weight.descriptor().shape().dimension(0U));
    elements = capacity_add(elements,
                            capacity_add(capacity_multiply(residual, 2U),
                                         capacity_multiply(intermediate, 3U)));
  }
  const auto compute_width = storage == detail::ComputeStorage::bfloat16
                                 ? sizeof(std::uint16_t)
                                 : sizeof(float);
  auto device = capacity_add(capacity_multiply(elements, compute_width),
                             sizeof(std::uint32_t));
  device = capacity_add(
      device,
      capacity_multiply(output, request.output_projection_bias.has_value()
                                    ? sizeof(float) + compute_width
                                    : compute_width));
  if (storage == detail::ComputeStorage::bfloat16) {
    // Persistent input conversion staging and its status, separate from compute
    // input.
    device = capacity_add(
        device, capacity_add(capacity_multiply(input.storage_extent_elements(),
                                               sizeof(float)),
                             sizeof(std::uint32_t)));
  }
  const auto metadata = capacity_add(
      sizeof(InferenceScratch),
      capacity_multiply(
          request.graph.graph.blocks.size(),
          sizeof(detail::OutputOnlyBlockBuffers) +
              sizeof(std::unique_ptr<detail::OutputOnlyBlockBuffers>)));
  return {
      .host = capacity_add(
          capacity_add(
              capacity_multiply(input.storage_extent_elements(), sizeof(float)),
              storage == detail::ComputeStorage::bfloat16
                  ? capacity_multiply(output, sizeof(std::uint16_t))
                  : 0U),
          metadata),
      .device = device,
  };
}

const detail::DeviceComputeBuffer &
evaluate_input(const dtypes::TensorView<float> &input,
               const InferenceWeights &weights, InferenceScratch &scratch,
               const detail::OutputOnlyContext &work) {
  const auto &projection = weights.graph.graph.graph.projection;
  kernels::detail::require_rank(input.descriptor(), 2U,
                                "resident inference input");
  const auto &shape = input.descriptor().shape();
  if (shape.dimension(0U) != projection.rows ||
      shape.dimension(1U) != projection.input_width) {
    throw kernels::KernelError(kernels::KernelErrorCode::dimension_mismatch,
                               "resident inference input dimensions differ");
  }
  detail::stage_physical_storage_into(input, scratch.input_staging);
  scratch.input.upload(scratch.input_staging, work.device->stream());
  detail::project_output_only_into(
      detail::project_device_matrix_view(scratch.input.data(),
                                         input.descriptor()),
      detail::project_device_matrix_view(weights.input_projection.data(),
                                         projection.weight_descriptor),
      {
          .rows = projection.rows,
          .input_width = projection.input_width,
          .output_width = projection.model_width,
      },
      scratch.projected, work);
  work.device->synchronize();
  const auto &graph = weights.graph.graph.graph.graph;
  const auto *residual = &scratch.projected;
  for (std::size_t index = 0U; index < weights.blocks.size(); ++index) {
    detail::block_output_only_into(
        detail::contiguous_matrix(*residual, projection.model_width),
        weights.blocks[index]->views(), graph.dimensions[index],
        *scratch.blocks[index], work);
    residual = &scratch.blocks[index]->next;
  }
  return *residual;
}

const detail::DeviceComputeBuffer &
evaluate_head(const detail::DeviceComputeBuffer &residual,
              const InferenceWeights &weights, InferenceScratch &scratch,
              const detail::OutputOnlyContext &work) {
  const auto &graph = weights.graph;
  const auto &final = graph.graph.final_normalization;
  const auto &head = graph.output_projection;
  detail::normalize_output_only_into(
      detail::contiguous_matrix(residual, head.model_width),
      detail::make_device_vector_view(weights.final_scale.data(),
                                      final.descriptor),
      graph.graph.graph.graph.dimensions.front(), scratch.normalized, work);
  std::optional<detail::DeviceVectorView> bias;
  if (weights.output_bias.has_value()) {
    if (!head.bias_descriptor.has_value()) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "resident output bias descriptor is missing");
    }
    bias.emplace(detail::make_device_vector_view(weights.output_bias->data(),
                                                 *head.bias_descriptor));
  }
  detail::output_head_only_into(
      scratch.normalized,
      detail::project_device_matrix_view(weights.output_projection.data(),
                                         head.weight_descriptor),
      bias,
      {
          .rows = head.rows,
          .input_width = head.model_width,
          .output_width = head.output_width,
      },
      scratch.output, scratch.biased ? &*scratch.biased : nullptr, work);
  return scratch.biased ? *scratch.biased : scratch.output;
}

} // namespace

class DeviceResidentInferenceOwner::State final {
public:
  detail::DeviceContext context;
  std::unique_ptr<InferenceWeights> weights;
  std::unique_ptr<InferenceScratch> scratch;
  bool reuse_once = false;
  std::uint64_t completed = 0U;
  std::uint64_t launched_projections = 0U;
  ResidentInferenceResources resources;

  State(const DeviceOutputProjectedResidualGraphForwardRequest &request,
        const configuration::ExecutionConfiguration &execution,
        const std::optional<engine::capacity::MaterializationLimit> &host_limit,
        std::size_t injected_workspace_bytes)
      : context(injected_workspace_bytes) {
    detail::require_device_binding(execution, context.architecture());
    detail::select_graph_compute_storage(execution, context);
    resources.known_host_bytes =
        require_weight_capacity(request, context, host_limit);
    resources.known_host_bytes_without_workspace = resources.known_host_bytes;
    weights = std::make_unique<InferenceWeights>(
        detail::prepare_output_projected_graph(request), context);
    scratch = std::make_unique<InferenceScratch>(weights->graph,
                                                 context.compute_storage());
    prepare_inference_products(*weights, *scratch, context);
    if (context.compute_storage() == detail::ComputeStorage::bfloat16) {
      const auto &provider = context.hipblaslt_handle();
      resources.known_host_bytes = require_weight_capacity(
          request, context, host_limit, provider.required_workspace_bytes());
      provider.reserve_workspace();
    }
  }
};

DeviceResidentInferenceOwner::DeviceResidentInferenceOwner(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    const configuration::ExecutionConfiguration &execution,
    const std::optional<engine::capacity::MaterializationLimit> &host_limit,
    std::size_t injected_workspace_bytes) {
  detail::require_graph_execution_configuration(execution);
  state_ = std::make_unique<State>(request, execution, host_limit,
                                   injected_workspace_bytes);
}

DeviceResidentInferenceOwner::~DeviceResidentInferenceOwner() = default;
DeviceResidentInferenceOwner::DeviceResidentInferenceOwner(
    DeviceResidentInferenceOwner &&) noexcept = default;
DeviceResidentInferenceOwner &DeviceResidentInferenceOwner::operator=(
    DeviceResidentInferenceOwner &&) noexcept = default;

DeviceGraphOutputResult
DeviceResidentInferenceOwner::predict(const dtypes::TensorView<float> &input) {
  if (!state_) {
    throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                             "resident inference owner was moved from");
  }
  auto &scratch = *state_->scratch;
  scratch.status.zero(state_->context.stream(),
                      "resident inference status initialization");
  const detail::OutputOnlyContext work{
      .device = &state_->context,
      .status = scratch.status.data(),
      .epsilon = state_->weights->graph.graph.graph.graph.compute_epsilon,
      .launched_projections = &state_->launched_projections,
  };
  const auto before = state_->launched_projections;
  const detail::DeviceComputeBuffer *output =
      scratch.biased ? &*scratch.biased : &scratch.output;
  if (!std::exchange(state_->reuse_once, false)) {
    const auto &residual =
        evaluate_input(input, *state_->weights, scratch, work);
    output = &evaluate_head(residual, *state_->weights, scratch, work);
  }
  const auto &head = state_->weights->graph.output_projection;
  auto result = detail::publish_output_only(
      *output, std::nullopt, {.rows = head.rows, .columns = head.output_width},
      work, scratch.publication_codes);
  detail::require_inference_projection_count(
      state_->launched_projections - before, state_->weights->blocks.size());
  ++state_->completed;
  return result;
}

void DeviceResidentInferenceOwner::inject_output_reuse_once() {
  if (!state_ || state_->completed == 0U) {
    throw DeviceBackendError(
        DeviceBackendErrorCode::runtime_failure,
        "reuse control requires one completed real prediction");
  }
  state_->reuse_once = true;
}

std::uint64_t
DeviceResidentInferenceOwner::completed_forward_count() const noexcept {
  return state_ ? state_->completed : 0U;
}

std::uint64_t
DeviceResidentInferenceOwner::launched_projection_count() const noexcept {
  return state_ ? state_->launched_projections : 0U;
}

std::uint64_t
DeviceResidentInferenceOwner::resident_weight_bytes() const noexcept {
  return state_ ? state_->weights->byte_count : 0U;
}

std::size_t
DeviceResidentInferenceOwner::prepared_matrix_problem_count() const noexcept {
  return state_ ? state_->context.prepared_matrix_problem_count() : 0U;
}

ResidentInferenceResources
DeviceResidentInferenceOwner::preparation_resources() const noexcept {
  auto resources = state_ ? state_->resources : ResidentInferenceResources{};
  if (state_) {
    resources.matrix = state_->context.matrix_resources();
  }
  return resources;
}

} // namespace kamerton::hip::backend
