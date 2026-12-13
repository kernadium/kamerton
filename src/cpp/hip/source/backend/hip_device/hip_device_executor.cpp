#include "hip_device_executor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "../matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../optimizer_device/optimizer_device_port.hpp"
#include "hip_device_resources.hpp"
#include "hip_device_validation.hpp"

namespace kamerton::hip::backend {
namespace {

using configuration::ExecutionConfiguration;

} // namespace

namespace detail {

std::atomic<StreamCompletionWait> &stream_completion_wait_slot() noexcept {
  static std::atomic<StreamCompletionWait> slot{nullptr};
  return slot;
}

} // namespace detail

DeviceBackendError::DeviceBackendError(DeviceBackendErrorCode code,
                                       std::string_view message)
    : std::runtime_error(std::string(message)), code_(code) {}

class HipDeviceExecutor::Implementation final {
public:
  Implementation()
      : context_(), device_name_(context_.device_name()),
        architecture_(context_.architecture()), optimizer_port_(context_) {}

  [[nodiscard]] detail::DeviceContext &context() noexcept { return context_; }
  [[nodiscard]] HipOptimizerDevicePort &optimizer_port() noexcept {
    return optimizer_port_;
  }
  [[nodiscard]] std::string_view device_name() const noexcept {
    return device_name_;
  }
  [[nodiscard]] std::string_view architecture() const noexcept {
    return architecture_;
  }
  [[nodiscard]] std::int32_t compute_unit_count() const noexcept {
    return context_.compute_unit_count();
  }
  [[nodiscard]] std::int32_t device_ordinal() const noexcept {
    return context_.device_index();
  }
  [[nodiscard]] std::size_t total_memory_bytes() const noexcept {
    return context_.total_memory_bytes();
  }
  [[nodiscard]] bool is_integrated() const noexcept {
    return context_.is_integrated();
  }
  [[nodiscard]] const detail::HipBlasLtHandle &hipblaslt_handle() {
    return context_.hipblaslt_handle();
  }

private:
  detail::DeviceContext context_;
  std::string device_name_;
  std::string architecture_;
  HipOptimizerDevicePort optimizer_port_;
};

HipDeviceExecutor::HipDeviceExecutor()
    : implementation_(std::make_unique<Implementation>()) {}

HipDeviceExecutor::~HipDeviceExecutor() = default;
HipDeviceExecutor::HipDeviceExecutor(HipDeviceExecutor &&) noexcept = default;
HipDeviceExecutor &
HipDeviceExecutor::operator=(HipDeviceExecutor &&) noexcept = default;

std::string_view HipDeviceExecutor::device_name() const noexcept {
  return implementation_->device_name();
}

std::string_view HipDeviceExecutor::architecture() const noexcept {
  return implementation_->architecture();
}

std::int32_t HipDeviceExecutor::compute_unit_count() const noexcept {
  return implementation_->compute_unit_count();
}

std::int32_t HipDeviceExecutor::device_ordinal() const noexcept {
  return implementation_->device_ordinal();
}

std::size_t HipDeviceExecutor::total_memory_bytes() const noexcept {
  return implementation_->total_memory_bytes();
}

bool HipDeviceExecutor::is_integrated() const noexcept {
  return implementation_->is_integrated();
}

detail::DeviceContext &HipDeviceExecutor::context() noexcept {
  return implementation_->context();
}

void HipDeviceExecutor::admit_graph_execution(
    const ExecutionConfiguration &execution_configuration) {
  detail::require_graph_execution_configuration(execution_configuration);
  detail::require_device_binding(execution_configuration, architecture());
  detail::select_graph_compute_storage(execution_configuration, context());
}

DeviceRouteEvidence HipDeviceExecutor::route_evidence(
    const ExecutionConfiguration &execution_configuration,
    std::string numeric_route, std::string reduction_route,
    std::string_view contraction_policy) const {
  return detail::make_route_evidence(
      execution_configuration, std::string(device_name()),
      std::string(architecture()), std::move(numeric_route),
      std::move(reduction_route), contraction_policy);
}

const detail::HipBlasLtHandle &HipDeviceExecutor::hipblaslt_handle() {
  return implementation_->hipblaslt_handle();
}

HipOptimizerDevicePort &HipDeviceExecutor::optimizer_device_port() noexcept {
  return implementation_->optimizer_port();
}

} // namespace kamerton::hip::backend
