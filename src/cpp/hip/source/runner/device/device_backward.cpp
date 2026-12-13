#include "../capability/capability_route.hpp"
#include "../forward_internal.hpp"
#include "../runner_internal.hpp"
#include "../training/training_internal.hpp"
#include "device_graph_views.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hip::runner::detail {
namespace {

/** The device gradient for one registry parameter, selected by its graph role
 * and block ordinal so the snapshot keeps the exact registry order and names.
 */
[[nodiscard]] const dtypes::OwnedTensor<float> &device_parameter_gradient(
    const backend::DeviceGraphLossBackwardResult &gradients,
    const configuration::ParameterShapeDescriptor &descriptor) {
  return select_graph_role_member(
      gradients, descriptor,
      GraphRoleAccess<backend::DeviceGraphLossBackwardResult,
                      backend::DeviceResidualBlockGradients,
                      dtypes::OwnedTensor<float>>{
          .blocks = &backend::DeviceGraphLossBackwardResult::blocks,
          .block_normalization_scale = &backend::DeviceResidualBlockGradients::
                                           normalization_scale_gradient,
          .block_up_projection_weight = &backend::DeviceResidualBlockGradients::
                                            up_projection_weight_gradient,
          .block_gate_projection_weight =
              &backend::DeviceResidualBlockGradients::
                  gate_projection_weight_gradient,
          .block_down_projection_weight =
              &backend::DeviceResidualBlockGradients::
                  down_projection_weight_gradient,
          .input_projection_weight = &backend::DeviceGraphLossBackwardResult::
                                         input_projection_weight_gradient,
          .final_normalization_scale = &backend::DeviceGraphLossBackwardResult::
                                           final_normalization_scale_gradient,
          .output_projection_weight = &backend::DeviceGraphLossBackwardResult::
                                          output_projection_weight_gradient,
          .output_projection_bias = &backend::DeviceGraphLossBackwardResult::
                                        output_projection_bias_gradient,
          .missing_block_message = "device graph omitted a block gradient",
          .missing_parameter_message =
              "device graph omitted a parameter gradient",
      });
}

/** Device loss and complete graph gradients from one retained device forward;
 * every value is downloaded once for publication only. */
struct DeviceBackwardComputation final {
  dtypes::OwnedTensor<float> loss;
  backend::DeviceGraphLossBackwardResult gradients;
  std::vector<tensorpack::TensorRecord> cache_records;
};

} // namespace

inline namespace forward_internal {

[[nodiscard]] DeviceBackwardRecords compute_device_backward_records(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    const AdmittedActivationCache *cache, bool observe_cache) {
  const auto identity = require_loss_identity(
      configuration, "device backward requires a configured loss");
  const auto input = [&] {
    const auto shape = source_shape(configuration, "input");
    if (cache == nullptr) {
      return read_source<float>(input_named(inputs, "input"), "input", shape);
    }
    const auto *record = cache->tensors.find("input");
    if (record == nullptr) {
      throw std::logic_error("admitted cache omitted its input store");
    }
    if (record->element_data_type() == dtypes::ElementDataType::bfloat16) {
      std::vector<float> values;
      std::size_t offset = 0U;
      while (offset < record->payload().size()) {
        values.push_back(
            std::bit_cast<float>(static_cast<std::uint32_t>(wire::read_unsigned(
                                     record->payload(), offset, 2U))
                                 << 16U));
      }
      return dtypes::OwnedTensor<float>(std::move(values), shape);
    }
    return read_tensor_record<float>(*record, shape);
  }();
  const auto target_values =
      read_target(configuration, input_named(inputs, "target"));
  const auto blocks = device_blocks(owner);
  const auto loss_request = device_loss_forward_request(
      owner, input.view(), blocks, identity, target_values);
  auto computed = with_device_target_refusal([&] {
    backend::HipDeviceExecutor executor;
    auto forward = executor.graph_loss_forward(
        loss_request, owner.execution_configuration(), nullptr, nullptr,
        cache == nullptr ? nullptr : &cache->tensors);
    dtypes::OwnedTensor<float> loss = forward.loss();
    // Backward consumes this one-use state. Capture private observations from
    // the same original forward before consumption, never replay/reload it.
    auto cache_records = observe_cache
                             ? executor.dump_graph_cache(forward)
                             : std::vector<tensorpack::TensorRecord>{};
    return DeviceBackwardComputation{
        .loss = std::move(loss),
        .gradients = executor.graph_loss_backward(
            forward, owner.execution_configuration()),
        .cache_records = std::move(cache_records),
    };
  });
  std::vector<tensorpack::TensorRecord> backward_records{
      output_record("loss", computed.loss),
      std::visit(
          [](const auto &value) {
            return output_record("input_gradient", value);
          },
          publish_device_compute(std::move(computed.gradients.input_gradient),
                                 owner.execution_configuration())),
  };
  std::vector<tensorpack::TensorRecord> gradient_records;
  for (const auto &entry : owner.parameter_registry().entries()) {
    const auto &gradient =
        device_parameter_gradient(computed.gradients, entry.descriptor());
    if (gradient.shape() != entry.shape()) {
      throw std::logic_error(
          "device parameter gradient shape differs from its parameter");
    }
    gradient_records.push_back(output_record(entry.canonical_name(), gradient));
  }
  return {
      .activation_cache = std::move(computed.cache_records),
      .backward = std::move(backward_records),
      .gradients = std::move(gradient_records),
  };
}

[[nodiscard]] BackwardArtifacts execute_device_backward(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    const AdmittedActivationCache *cache) {
  auto producer = producer_identity();
  const auto computed =
      compute_device_backward_records(configuration, inputs, owner, cache);
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    outputs.emplace_back(declaration, declaration.name() == "backward_output"
                                          ? encode_records(computed.backward)
                                          : encode_records(computed.gradients));
  }
  const auto &payload = input_named(outputs, "gradient_snapshot");
  auto snapshot = gradient_snapshot_identity(
      request, owner.parameter_registry(), payload,
      {
          .input = cache == nullptr ? input_named(inputs, "input").reference()
                                    : cache->input,
          .target = input_named(inputs, "target").reference(),
          .generation = owner.parameter_generation_identity(),
          .producer_verb = request.verb(),
          .producer = std::move(producer),
      });
  return {.outputs = std::move(outputs), .snapshot = std::move(snapshot)};
}

} // namespace forward_internal

namespace {

/** One resident gradient downloaded for the declared gradient_snapshot
 * publication; the optimizer never consumes these host words. */
[[nodiscard]] std::vector<float>
published_gradient(backend::HipOptimizerDevicePort &port,
                   const optimizer::device_port::DeviceView &view) {
  const auto bytes = port.download_explicit_state_view(
      view, optimizer::device_port::TransferPurpose::checkpoint_publication);
  const std::span<const std::byte> storage(bytes);
  std::vector<float> values;
  values.reserve(storage.size() / sizeof(float));
  for (std::size_t offset = 0U; offset < storage.size();
       offset += sizeof(float)) {
    std::array<std::byte, sizeof(float)> word{};
    std::ranges::copy(storage.subspan(offset, sizeof(float)), word.begin());
    const auto bits = std::bit_cast<std::uint32_t>(word);
    dtypes::validate_finite(bits, dtypes::Binary32Bits{});
    values.push_back(std::bit_cast<float>(bits));
  }
  return values;
}

struct ResidentComputation final {
  dtypes::OwnedTensor<float> loss;
  backend::DeviceResidentGraphStep step;
};

} // namespace

inline namespace forward_internal {

configuration::LossIdentity
require_loss_identity(const configuration::AdmittedConfiguration &configuration,
                      std::string_view message) {
  const auto identity = workload(configuration).loss_identity();
  if (!identity.has_value()) {
    usage(message);
  }
  return *identity;
}

backend::DeviceGraphLossForwardRequest device_loss_forward_request(
    const engine::InitializedEngine &owner,
    const dtypes::TensorView<float> &input,
    std::span<const backend::DeviceResidualBlockParameters> blocks,
    configuration::LossIdentity loss_identity,
    const SourceTarget &target_values) {
  return {
      .graph = device_graph(owner, input, blocks),
      .loss_identity = loss_identity,
      .target = std::visit(
          [](const auto &values) -> backend::DeviceGraphLossTarget {
            return values.view();
          },
          target_values),
  };
}

} // namespace forward_internal

DeviceGraphPhase execute_device_graph_phase(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    backend::HipDeviceExecutor &executor) {
  const auto identity = require_loss_identity(
      configuration, "device train-step requires a configured loss");
  const auto input = read_source<float>(input_named(inputs, "input"), "input",
                                        source_shape(configuration, "input"));
  const auto target_values =
      read_target(configuration, input_named(inputs, "target"));
  auto producer = producer_identity();
  const auto blocks = device_blocks(owner);
  const auto loss_request = device_loss_forward_request(
      owner, input.view(), blocks, identity, target_values);
  auto computed = with_device_target_refusal([&] {
    auto forward = executor.graph_loss_forward(loss_request,
                                               owner.execution_configuration());
    dtypes::OwnedTensor<float> loss = forward.loss();
    return ResidentComputation{
        .loss = std::move(loss),
        .step = executor.graph_loss_backward_resident(
            forward, owner.execution_configuration()),
    };
  });
  auto &port = executor.optimizer_device_port();
  optimizer::DeviceParameterGradientViews views;
  std::vector<tensorpack::TensorRecord> gradient_records;
  for (const auto &entry : owner.parameter_registry().entries()) {
    views.parameters.push_back(
        resident_view(computed.step.parameters, entry.descriptor()));
    const auto &gradient =
        resident_view(computed.step.gradients, entry.descriptor());
    views.gradients.push_back(gradient);
    gradient_records.push_back(
        output_record(entry.canonical_name(),
                      dtypes::OwnedTensor<float>(
                          published_gradient(port, gradient), entry.shape())));
  }
  const std::array backward_records{
      output_record("loss", computed.loss),
      std::visit(
          [](const auto &value) {
            return output_record("input_gradient", value);
          },
          publish_device_compute(std::move(computed.step.input_gradient),
                                 owner.execution_configuration())),
  };
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "output") {
      outputs.emplace_back(
          declaration,
          std::visit(
              [](const auto &value) { return encode_output("output", value); },
              publish_device_compute(std::move(computed.step.prediction),
                                     owner.execution_configuration())));
    } else if (declaration.name() == "backward_output") {
      outputs.emplace_back(declaration, encode_records(backward_records));
    } else if (declaration.name() == "gradient_snapshot") {
      outputs.emplace_back(declaration, encode_records(gradient_records));
    }
  }
  const auto &payload = input_named(outputs, "gradient_snapshot");
  auto snapshot = gradient_snapshot_identity(
      request, owner.parameter_registry(), payload, std::move(producer));
  return {
      .artifacts =
          {
              .outputs = std::move(outputs),
              .snapshot = std::move(snapshot),
          },
      .views = std::move(views),
  };
}

} // namespace kamerton::hip::runner::detail
#endif
