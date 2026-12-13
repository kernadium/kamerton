#pragma once

#include "../residual_graph/output_projected_residual_graph_state.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::backend::detail {

/** Persistence access owned by the retained device graph. Parameter authority
 * remains with the caller's authenticated graph request; these records contain
 * the actual retained activations, not a replay of graph arithmetic. */
class DeviceGraphCacheCodec final {
public:
  [[nodiscard]] static std::vector<tensorpack::TensorRecord>
  dump(DeviceOutputProjectedResidualGraphForwardState &state,
       DeviceContext &context, bool include_compute_parameters = false);
  static void restore(DeviceOutputProjectedResidualGraphForwardState &state,
                      const tensorpack::TensorPack &cache,
                      DeviceContext &context);

private:
  struct Store final {
    std::string name;
    ::kamerton::configuration::TensorShape shape;
    std::variant<DeviceComputeBuffer *, DeviceBuffer<float> *> buffer;
    [[nodiscard]] std::size_t size() const {
      return std::visit([](auto *value) { return value->size(); }, buffer);
    }
    [[nodiscard]] ComputeStorage storage() const {
      return std::visit(
          [](auto *value) {
            if constexpr (std::is_same_v<decltype(value),
                                         DeviceComputeBuffer *>) {
              return value->storage();
            } else {
              return ComputeStorage::binary32;
            }
          },
          buffer);
    }
    void download(std::span<float> values, hipStream_t stream) const {
      std::visit([&](auto *value) { value->download(values, stream); }, buffer);
    }
    void upload(std::span<const float> values, hipStream_t stream) const {
      std::visit([&](auto *value) { value->upload(values, stream); }, buffer);
    }
  };
  [[nodiscard]] static std::vector<Store>
  stores(DeviceOutputProjectedResidualGraphForwardState &state);
  [[nodiscard]] static std::vector<Store>
  parameter_stores(DeviceOutputProjectedResidualGraphForwardState &state);
};

} // namespace kamerton::hip::backend::detail
