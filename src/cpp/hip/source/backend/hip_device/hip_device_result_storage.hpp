#pragma once

#include <memory>
#include <utility>

#include "hip_device_types.hpp"

namespace kamerton::hip::backend {

class HipDeviceExecutor;

namespace detail {

/** Passkey restricting public forward-result construction to HipDeviceExecutor.
 */
class ForwardResultKey final {
private:
  friend class ::kamerton::hip::backend::HipDeviceExecutor;
  ForwardResultKey() = default;
};

/** Move-only owner of published forward values plus an opaque retained device
 * state whose complete type is needed only where the storage is instantiated.
 */
template <typename Values, typename State>
class DeviceForwardResultStorage final {
public:
  DeviceForwardResultStorage(Values values, std::unique_ptr<State> &&state);
  ~DeviceForwardResultStorage();
  DeviceForwardResultStorage(const DeviceForwardResultStorage &) = delete;
  DeviceForwardResultStorage &
  operator=(const DeviceForwardResultStorage &) = delete;
  DeviceForwardResultStorage(DeviceForwardResultStorage &&) noexcept;
  DeviceForwardResultStorage &operator=(DeviceForwardResultStorage &&) noexcept;

  [[nodiscard]] const Values &values() const noexcept { return values_; }
  [[nodiscard]] std::unique_ptr<State> &state() noexcept { return state_; }
  [[nodiscard]] const std::unique_ptr<State> &state() const noexcept {
    return state_;
  }

private:
  Values values_;
  std::unique_ptr<State> state_;
};

/** Shared move-only base for device forward results holding published values
 * and one opaque retained state. */
template <typename Values, typename State> class DeviceForwardResultBase {
public:
  using HostTensor = dtypes::OwnedTensor<float>;

  DeviceForwardResultBase(ForwardResultKey /*key*/, Values values,
                          std::unique_ptr<State> &&state)
      : storage_(std::move(values), std::move(state)) {}
  DeviceForwardResultBase(const DeviceForwardResultBase &) = delete;
  DeviceForwardResultBase &operator=(const DeviceForwardResultBase &) = delete;

  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return storage_.values().route;
  }

protected:
  DeviceForwardResultBase(Values values, std::unique_ptr<State> &&state)
      : storage_(std::move(values), std::move(state)) {}
  ~DeviceForwardResultBase() = default;
  DeviceForwardResultBase(DeviceForwardResultBase &&) noexcept = default;
  DeviceForwardResultBase &
  operator=(DeviceForwardResultBase &&) noexcept = default;

  [[nodiscard]] const Values &values() const noexcept {
    return storage_.values();
  }
  [[nodiscard]] std::unique_ptr<State> &retained_state() noexcept {
    return storage_.state();
  }

private:
  friend class ::kamerton::hip::backend::HipDeviceExecutor;
  DeviceForwardResultStorage<Values, State> storage_;
};

} // namespace detail
} // namespace kamerton::hip::backend
