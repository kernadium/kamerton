#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../graph/graph_tensor_view.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"

namespace kamerton::kokkos::engine::detail {

/** One immutable compute parameter; BF16 has real owned uint16 storage. */
template <backend::DeviceComputeElement Element>
class ComputeParameterEntry final {
public:
  explicit ComputeParameterEntry(const ParameterRegistryEntry &source);
  ComputeParameterEntry(std::string name,
                        ::kamerton::configuration::TensorShape shape,
                        backend::DeviceStorage<Element> restored);

  [[nodiscard]] const std::string &canonical_name() const noexcept {
    return name_;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] backend::BasicDeviceTensorView<Element> view() const {
    return view_;
  }

private:
  std::string name_;
  ::kamerton::configuration::TensorShape shape_;
  // Stable View-object address authenticates the descriptor even as entries
  // and the containing graph authority move. FP32 may borrow the master view.
  std::unique_ptr<backend::DeviceStorage<Element>> storage_;
  backend::BasicDeviceTensorView<Element> view_;
};

/** Exact actual operands retained by forward and reused without conversion. */
template <backend::DeviceComputeElement Element>
class ComputeParameterRegistry final {
public:
  explicit ComputeParameterRegistry(const ParameterRegistry &source);
  explicit ComputeParameterRegistry(
      std::vector<ComputeParameterEntry<Element>> entries);

  [[nodiscard]] std::span<const ComputeParameterEntry<Element>>
  entries() const noexcept {
    return entries_;
  }
  [[nodiscard]] const ComputeParameterEntry<Element> &
  get(std::string_view name) const;

private:
  std::vector<ComputeParameterEntry<Element>> entries_;
};

} // namespace kamerton::kokkos::engine::detail
