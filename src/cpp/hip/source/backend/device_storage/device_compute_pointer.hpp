#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <type_traits>

// The view ABI is backend-private. Its dtype parameter describes physical
// storage, not arithmetic: all project operators evaluate in binary32.
#ifdef __HIPCC__
#define KAMERTON_COMPUTE_HOST_DEVICE __host__ __device__
#else
#define KAMERTON_COMPUTE_HOST_DEVICE
#endif

namespace kamerton::hip::backend::detail {

enum class ComputeStorage : std::uint8_t { binary32, bfloat16 };

/** One non-owning, explicitly dtype-bound compute-storage address. */
template <typename Element> class DeviceComputePointer final {
public:
  KAMERTON_COMPUTE_HOST_DEVICE DeviceComputePointer() = default;
  // Rule: cppcoreguidelines-explicit-constructor,misc-explicit-constructor
  // Reason: Pointer-like views intentionally accept FP32 pointers and mutable
  // views.
  // Owner: CPP HIP
  // NOLINTBEGIN(cppcoreguidelines-explicit-constructor,misc-explicit-constructor)
  KAMERTON_COMPUTE_HOST_DEVICE DeviceComputePointer(Element *values)
      : values_(values) {}
  KAMERTON_COMPUTE_HOST_DEVICE DeviceComputePointer(void *values,
                                                    ComputeStorage storage)
    requires(!std::is_const_v<Element>)
      : values_(values), storage_(storage) {}
  KAMERTON_COMPUTE_HOST_DEVICE DeviceComputePointer(const void *values,
                                                    ComputeStorage storage)
    requires(std::is_const_v<Element>)
      : values_(values), storage_(storage) {}
  template <typename OtherElement>
  KAMERTON_COMPUTE_HOST_DEVICE
  DeviceComputePointer(DeviceComputePointer<OtherElement> values)
    requires(std::is_const_v<Element> && std::is_same_v<OtherElement, float>)
      : values_(values.raw()), storage_(values.storage()) {}
  // NOLINTEND(cppcoreguidelines-explicit-constructor,misc-explicit-constructor)

  using Address =
      std::conditional_t<std::is_const_v<Element>, const void *, void *>;
  [[nodiscard]] KAMERTON_COMPUTE_HOST_DEVICE Address raw() const noexcept {
    return values_;
  }
  [[nodiscard]] KAMERTON_COMPUTE_HOST_DEVICE ComputeStorage
  storage() const noexcept {
    return storage_;
  }
  [[nodiscard]] KAMERTON_COMPUTE_HOST_DEVICE float
  load(std::uint64_t index) const {
    if (storage_ == ComputeStorage::binary32) {
      return *std::next(static_cast<const float *>(values_),
                        static_cast<std::ptrdiff_t>(index));
    }
    // contract: exact bf16 widening, NUMERICS-001 mode_table.bf16.
    const auto code = *std::next(static_cast<const std::uint16_t *>(values_),
                                 static_cast<std::ptrdiff_t>(index));
    return std::bit_cast<float>(static_cast<std::uint32_t>(code) << 16U);
  }
  KAMERTON_COMPUTE_HOST_DEVICE void store(std::uint64_t index,
                                          float value) const
    requires(!std::is_const_v<Element>)
  {
    if (storage_ == ComputeStorage::binary32) {
      *std::next(static_cast<float *>(values_),
                 static_cast<std::ptrdiff_t>(index)) = value;
      return;
    }
    // contract: one RNE bf16 store; preserve infinities and canonicalize NaN.
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const bool nonfinite = (bits & 0x7F80'0000U) == 0x7F80'0000U;
    const std::uint32_t rounded =
        nonfinite ? bits : bits + 0x7FFFU + ((bits >> 16U) & 1U);
    *std::next(static_cast<std::uint16_t *>(values_),
               static_cast<std::ptrdiff_t>(index)) =
        nonfinite && (bits & 0x007F'FFFFU) != 0U
            ? static_cast<std::uint16_t>(0x7FC0U)
            : static_cast<std::uint16_t>(rounded >> 16U);
  }

  class Reference final {
  public:
    KAMERTON_COMPUTE_HOST_DEVICE Reference(DeviceComputePointer values,
                                           std::uint64_t index)
        : values_(values.raw()), storage_(values.storage()), index_(index) {}
    KAMERTON_COMPUTE_HOST_DEVICE Reference(const Reference &) = default;
    KAMERTON_COMPUTE_HOST_DEVICE Reference(Reference &&) = default;
    KAMERTON_COMPUTE_HOST_DEVICE ~Reference() = default;
    // Rule: cppcoreguidelines-explicit-constructor,misc-explicit-constructor
    // Reason: Writable element proxies must widen implicitly in the shared
    // kernel math.
    // Owner: CPP HIP
    // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,misc-explicit-constructor)
    [[nodiscard]] KAMERTON_COMPUTE_HOST_DEVICE operator float() const {
      return DeviceComputePointer(values_, storage_).load(index_);
    }
    KAMERTON_COMPUTE_HOST_DEVICE Reference &operator=(float value) {
      DeviceComputePointer(values_, storage_).store(index_, value);
      return *this;
    }
    KAMERTON_COMPUTE_HOST_DEVICE Reference &operator=(const Reference &value) {
      return *this = static_cast<float>(value);
    }
    KAMERTON_COMPUTE_HOST_DEVICE Reference &
    operator=(Reference &&value) noexcept {
      return *this = static_cast<float>(value);
    }

  private:
    Address values_;
    ComputeStorage storage_;
    std::uint64_t index_;
  };

  [[nodiscard]] KAMERTON_COMPUTE_HOST_DEVICE float
  operator[](std::uint64_t index) const
    requires(std::is_const_v<Element>)
  {
    return load(index);
  }
  [[nodiscard]] KAMERTON_COMPUTE_HOST_DEVICE Reference
  operator[](std::uint64_t index) const
    requires(!std::is_const_v<Element>)
  {
    return Reference(*this, index);
  }

private:
  Address values_ = nullptr;
  ComputeStorage storage_ = ComputeStorage::binary32;
};

using DeviceComputeReadPointer = DeviceComputePointer<const float>;
using DeviceComputeWritePointer = DeviceComputePointer<float>;

} // namespace kamerton::hip::backend::detail

#undef KAMERTON_COMPUTE_HOST_DEVICE
