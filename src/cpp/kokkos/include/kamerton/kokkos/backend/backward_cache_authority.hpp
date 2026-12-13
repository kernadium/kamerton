#pragma once

#include <atomic>
#include <string_view>
#include <utility>

#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend::detail {

struct BackwardCacheAuthorityKey;

template <typename Outputs, typename Cache>
class ForwardResultWithBackwardCache;

/** Move-only one-use authority guarding a retained backward cache payload. */
template <typename Cache> class OneUseBackwardCache final {
public:
  OneUseBackwardCache(const OneUseBackwardCache &) = delete;
  OneUseBackwardCache &operator=(const OneUseBackwardCache &) = delete;
  ~OneUseBackwardCache() = default;

  [[nodiscard]] bool available() const noexcept { return available_.load(); }

  /** Return the guarded payload only while this one-use authority is fresh. */
  [[nodiscard]] const Cache &require() const {
    if (!available_.load()) {
      throw DeviceError(DeviceErrorCode::stale_or_missing_cache, refusal_);
    }
    return payload_;
  }

  /** Non-consuming read of retained metadata for structural precedence checks
   * even after consumption. */
  [[nodiscard]] const Cache &metadata() const noexcept { return payload_; }

private:
  template <typename, typename> friend class ForwardResultWithBackwardCache;

  OneUseBackwardCache(Cache payload, std::string_view refusal,
                      const BackwardCacheAuthorityKey & /*key*/)
      : payload_(std::move(payload)), refusal_(refusal) {}

  OneUseBackwardCache(OneUseBackwardCache &&other) noexcept
      : payload_(std::move(other.payload_)), refusal_(other.refusal_),
        available_(other.available_.exchange(false)) {}

  OneUseBackwardCache &operator=(OneUseBackwardCache &&other) noexcept {
    if (this != &other) {
      payload_ = std::move(other.payload_);
      refusal_ = other.refusal_;
      available_.store(other.available_.exchange(false));
    }
    return *this;
  }

  /** Atomically commit one-use consumption using the private backend key. */
  void consume(const BackwardCacheAuthorityKey & /*key*/) {
    bool expected = true;
    if (!available_.compare_exchange_strong(expected, false)) {
      throw DeviceError(DeviceErrorCode::stale_or_missing_cache, refusal_);
    }
  }

  Cache payload_;
  std::string_view refusal_;
  std::atomic<bool> available_{true};
};

/** Encapsulated move-only forward result pairing immutable outputs and route
 * with one private one-use backward cache authority. */
template <typename Outputs, typename Cache>
class ForwardResultWithBackwardCache final {
public:
  ForwardResultWithBackwardCache(Outputs outputs, Cache cache_payload,
                                 std::string_view cache_refusal,
                                 DeviceRouteEvidence route,
                                 const BackwardCacheAuthorityKey &key)
      : outputs_(std::move(outputs)),
        backward_cache_(std::move(cache_payload), cache_refusal, key),
        route_(std::move(route)) {}

  ForwardResultWithBackwardCache(const ForwardResultWithBackwardCache &) =
      delete;
  ForwardResultWithBackwardCache &
  operator=(const ForwardResultWithBackwardCache &) = delete;
  ForwardResultWithBackwardCache(ForwardResultWithBackwardCache &&) noexcept =
      default;
  ForwardResultWithBackwardCache &
  operator=(ForwardResultWithBackwardCache &&) noexcept = default;
  ~ForwardResultWithBackwardCache() = default;

  [[nodiscard]] const Outputs &outputs() const noexcept { return outputs_; }

  [[nodiscard]] const OneUseBackwardCache<Cache> &
  backward_cache() const noexcept {
    return backward_cache_;
  }

  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return route_;
  }

  void consume_backward_cache(const BackwardCacheAuthorityKey &key) {
    backward_cache_.consume(key);
  }

private:
  Outputs outputs_;
  OneUseBackwardCache<Cache> backward_cache_;
  DeviceRouteEvidence route_;
};

} // namespace kamerton::kokkos::backend::detail
