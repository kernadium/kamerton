#include "../forward_internal.hpp"

#ifdef KAMERTON_HAS_HIP_DEVICE
#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace kamerton::hip::runner::detail::inline forward_internal {

[[nodiscard]] ForwardComputation
compute_device_forward(const engine::InitializedEngine &owner,
                       const dtypes::TensorView<float> &input,
                       const std::optional<engine::GraphTarget> &target,
                       bool retain_cache) {
  const auto blocks = device_blocks(owner);
  const auto graph = device_graph(owner, input, blocks);
  std::optional<backend::DeviceGraphOutputLoss> loss;
  if (target.has_value()) {
    const auto identity = owner.workload_configuration().loss_identity();
    if (!identity.has_value()) {
      usage("device forward target has no configured loss");
    }
    loss.emplace(backend::DeviceGraphOutputLoss{
        .identity = *identity,
        .target = *target,
    });
  }
  if (retain_cache) {
    return with_device_target_refusal([&] {
      backend::HipDeviceExecutor executor;
      std::vector<tensorpack::TensorRecord> records;
      std::optional<dtypes::OwnedTensor<float>> retained_loss;
      const bool bf16 = owner.execution_configuration().data_types().compute ==
                        configuration::NumericDataType::bf16;
      auto prediction = [&] -> engine::GraphOutput {
        if (loss.has_value()) {
          auto forward = executor.graph_loss_forward(
              {
                  .graph = graph,
                  .loss_identity = loss->identity,
                  .target = loss->target,
              },
              owner.execution_configuration());
          retained_loss.emplace(forward.loss());
          records = executor.dump_graph_cache(forward, bf16);
          const auto found = std::ranges::find(records, std::string("output"),
                                               &tensorpack::TensorRecord::name);
          if (found == records.end()) {
            throw std::logic_error("device cache omitted its output store");
          }
          const ::kamerton::configuration::TensorShape shape(
              std::array<std::uint64_t, 2U>{
                  static_cast<std::uint64_t>(
                      owner.workload_configuration().batch_size()),
                  static_cast<std::uint64_t>(
                      owner.model_configuration().output_width()),
              });
          if (bf16) {
            return read_tensor_record<dtypes::BFloat16>(*found, shape);
          }
          return read_tensor_record<float>(*found, shape);
        }
        auto forward = executor.staged_graph_forward(
            graph, owner.execution_configuration());
        records = executor.dump_graph_cache(forward, bf16);
        return publish_device_compute(forward.output(),
                                      owner.execution_configuration());
      }();
      if (!bf16) {
        for (const auto &entry : owner.parameter_registry().entries()) {
          records.push_back(output_record(
              "parameters." + entry.canonical_name(), entry.tensor()));
        }
      }
      return ForwardComputation{
          .prediction = std::move(prediction),
          .loss = std::move(retained_loss),
          .cache_records = std::move(records),
      };
    });
  }
  auto result = with_device_target_refusal([&] {
    backend::HipDeviceExecutor executor;
    return executor.graph_output(graph, loss, owner.execution_configuration());
  });
  return {
      .prediction = publish_device_compute(std::move(result.output),
                                           owner.execution_configuration()),
      .loss = std::move(result.loss),
      .cache_records = {},
  };
}

} // namespace kamerton::hip::runner::detail::inline forward_internal

#endif
