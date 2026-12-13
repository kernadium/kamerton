#pragma once

#include <utility>

#include "hip_device_result_storage.hpp"

namespace kamerton::hip::backend::detail {

template <typename Values, typename State>
DeviceForwardResultStorage<Values, State>::DeviceForwardResultStorage(
    Values values, std::unique_ptr<State> &&state)
    : values_(std::move(values)), state_(std::move(state)) {}

template <typename Values, typename State>
DeviceForwardResultStorage<Values, State>::~DeviceForwardResultStorage() =
    default;

template <typename Values, typename State>
DeviceForwardResultStorage<Values, State>::DeviceForwardResultStorage(
    DeviceForwardResultStorage &&) noexcept = default;

template <typename Values, typename State>
DeviceForwardResultStorage<Values, State> &
DeviceForwardResultStorage<Values, State>::operator=(
    DeviceForwardResultStorage &&) noexcept = default;

} // namespace kamerton::hip::backend::detail
