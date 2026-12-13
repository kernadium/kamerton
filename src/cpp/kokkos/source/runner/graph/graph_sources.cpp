#include "graph_request.hpp"

#include <array>
#include <type_traits>

#include "kamerton/kokkos/engine/gradient_state.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"

namespace kamerton::kokkos::runner::detail {

backend::DeviceTensorView GraphSources::input_view() const {
  return float_view(input, input_shape);
}

engine::GraphTarget GraphSources::target_view() const {
  return std::visit(
      [&](const auto &storage) -> engine::GraphTarget {
        using Storage = std::remove_cvref_t<decltype(storage)>;
        if constexpr (std::is_same_v<Storage, backend::DeviceFloatStorage>) {
          return float_view(storage, target_shape);
        } else {
          return class_index_view(storage, target_shape);
        }
      },
      target);
}

GraphSources
read_graph_sources(const configuration::AdmittedConfiguration &configuration,
                   std::span<const artifacts::ArtifactPayload> inputs,
                   bool need_input, bool need_target) {
  const auto input_shape = source_shape(configuration, "input");
  const auto target_shape = source_shape(configuration, "target");
  const bool classes = workload(configuration).loss_identity() ==
                       configuration::LossIdentity::softmax_cross_entropy;
  std::optional<tensorpack::TensorRecord> input;
  std::optional<tensorpack::TensorRecord> target;
  if (need_input) {
    input = read_one_tensor(
        input_payload(inputs, "input", tensor_contract, tensor_media),
        input_shape, contracts::ElementDataType::binary32);
  }
  if (need_target) {
    target = read_one_tensor(
        input_payload(inputs, "target", tensor_contract, tensor_media),
        target_shape,
        classes ? contracts::ElementDataType::unsigned32
                : contracts::ElementDataType::binary32);
  }
  GraphSources sources{
      .input_shape = input_shape,
      .target_shape = target_shape,
      .input = {},
      .target = backend::DeviceFloatStorage{},
  };
  if (input) {
    sources.input = upload_binary32(*input);
  }
  if (target) {
    if (classes) {
      sources.target = upload_class_indices(
          *target, static_cast<std::uint64_t>(
                       configuration.model_configuration().output_width()));
    } else {
      sources.target = upload_binary32(*target);
    }
  }
  return sources;
}

std::vector<artifacts::ArtifactPayload>
backward_payloads(const contracts::protocol::RunnerRequest &request,
                  const engine::GraphBackwardResult &computed) {
  const std::array records{
      tensor_record("loss", computed.loss()),
      tensor_record("input_gradient", computed.input_gradient()),
  };
  const auto bytes = tensorpack::write_tensor_pack(
      records, ::kamerton::tensorpack::record_resource_budget(records));
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "backward_output") {
      outputs.emplace_back(declaration, bytes);
    } else if (declaration.name() == "gradient_snapshot") {
      outputs.emplace_back(
          declaration, engine::dump_gradients(computed.gradient_registry()));
    }
  }
  return outputs;
}

} // namespace kamerton::kokkos::runner::detail
