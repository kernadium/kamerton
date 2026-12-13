#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "../hip_device/hip_device_resources.hpp"

namespace kamerton::hip::backend::detail {

/** Shared owner of one single-word device non-finite status buffer with fixed
 * stage diagnostic labels. */
class DeviceNonFiniteStatusOwner final {
public:
  struct Labels final {
    std::string_view reset_label;
    std::string_view extent_error_message;
  };

  explicit DeviceNonFiniteStatusOwner(Labels labels)
      : nonfinite_status_(1U), labels_(labels) {}
  ~DeviceNonFiniteStatusOwner() = default;

  DeviceNonFiniteStatusOwner(const DeviceNonFiniteStatusOwner &) = delete;
  DeviceNonFiniteStatusOwner &
  operator=(const DeviceNonFiniteStatusOwner &) = delete;
  DeviceNonFiniteStatusOwner(DeviceNonFiniteStatusOwner &&) = delete;
  DeviceNonFiniteStatusOwner &operator=(DeviceNonFiniteStatusOwner &&) = delete;

  void reset(DeviceContext &context) {
    nonfinite_status_.zero(context.stream(), labels_.reset_label);
  }

  void download(std::span<std::uint32_t> nonfinite_status,
                DeviceContext &context) const {
    nonfinite_status_.download_scalar(nonfinite_status, context.stream(),
                                      labels_.extent_error_message);
  }

  void download_unchecked(std::span<std::uint32_t> nonfinite_status,
                          DeviceContext &context) const {
    nonfinite_status_.download(nonfinite_status, context.stream());
  }

  [[nodiscard]] std::uint32_t *data() noexcept {
    return nonfinite_status_.data();
  }

private:
  DeviceBuffer<std::uint32_t> nonfinite_status_;
  Labels labels_;
};

} // namespace kamerton::hip::backend::detail
