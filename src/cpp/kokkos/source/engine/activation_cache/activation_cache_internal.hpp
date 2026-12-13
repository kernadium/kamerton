#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "../residual_swiglu_block/residual_swiglu_block_forward.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::engine {
class InitializedEngine;
}

namespace kamerton::kokkos::engine::detail {

struct CacheTensorSpec final {
  std::string name;
  ::kamerton::configuration::TensorShape shape;
  contracts::ElementDataType dtype;
};
struct CacheMatrixShapes final {
  std::uint64_t batch = 0U;
  ::kamerton::configuration::TensorShape residual;
  ::kamerton::configuration::TensorShape intermediate;

  [[nodiscard]] ::kamerton::configuration::TensorShape
  matrix(std::int32_t width) const {
    return ::kamerton::configuration::batch_matrix_shape(batch, width);
  }
};
using CacheDecodedValues =
    std::variant<std::vector<float>, std::vector<backend::DeviceBFloat16>>;
using CacheStorage = std::map<
    std::string,
    std::variant<backend::DeviceFloatStorage, backend::DeviceBFloat16Storage>,
    std::less<>>;

[[nodiscard]] CacheMatrixShapes
cache_matrix_shapes(const InitializedEngine &engine);
[[nodiscard]] std::vector<CacheTensorSpec>
cache_inventory(const InitializedEngine &engine);
[[nodiscard]] std::vector<CacheDecodedValues>
decode_cache_values(const InitializedEngine &engine,
                    const tensorpack::TensorPack &pack,
                    std::span<const CacheTensorSpec> inventory);
[[nodiscard]] CacheStorage
upload_cache_values(std::span<const CacheTensorSpec> inventory,
                    const std::vector<CacheDecodedValues> &decoded);

template <backend::DeviceComputeElement Element>
[[nodiscard]] backend::DeviceStorage<Element>
take_cache_storage(CacheStorage &storage, std::string_view name) {
  const auto found = storage.find(name);
  if (found == storage.end() ||
      !std::holds_alternative<backend::DeviceStorage<Element>>(found->second)) {
    throw EngineError(
        EngineErrorCode::tensorpack_refused,
        "validated cache inventory was consumed with a wrong name or dtype");
  }
  const auto node = storage.extract(found);
  return std::get<backend::DeviceStorage<Element>>(std::move(node.mapped()));
}

[[nodiscard]] std::string cache_block_prefix(std::size_t index);
template <backend::DeviceComputeElement Element>
[[nodiscard]] std::vector<Element>
capture_view(const backend::BasicDeviceTensorView<Element> &view);
template <backend::DeviceComputeElement Element>
[[nodiscard]] tensorpack::TensorRecord
capture_tensor_record(std::string name,
                      const backend::BasicDeviceTensorView<Element> &view);

class ActivationCacheBuilder final {
public:
  template <backend::DeviceComputeElement Element>
  [[nodiscard]] static BasicResidualSwiGluBlockForwardResult<Element>
  block(backend::BasicDeviceRmsNormForwardResult<Element> normalization,
        backend::BasicDeviceMatrixMultiplicationResult<Element> up,
        backend::BasicDeviceMatrixMultiplicationResult<Element> gate,
        backend::DeviceStorage<Element> gated,
        backend::BasicDeviceMatrixMultiplicationResult<Element> down,
        backend::BasicDeviceResidualForwardResult<Element> residual,
        const backend::DeviceRouteEvidence &route);
};

} // namespace kamerton::kokkos::engine::detail
