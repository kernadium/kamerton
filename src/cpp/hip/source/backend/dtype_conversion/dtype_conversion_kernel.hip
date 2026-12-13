#include "dtype_conversion_kernel.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <type_traits>

#include "../device_storage/bf16_storage_device.hpp"
#include "../device_storage/device_tensor_index_device.hpp"
#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

__global__ void
device_dtype_conversion_kernel(DeviceTensorView source,
                               std::uint64_t element_count, float *result,
                               std::uint32_t *nonfinite_status) {
  const std::uint64_t logical_index = launched_element();
  if (logical_index >= element_count) {
    return;
  }
  const float value =
      source.values[logical_storage_index(logical_index, source)];
  record_nonfinite(value,
                   status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                   nonfinite_status);
  result[logical_index] = value;
  record_nonfinite(
      result[logical_index],
      status_mask(NonFiniteDeviceStatusBit::dtype_conversion_nonfinite),
      nonfinite_status);
}

__global__ void device_bf16_dtype_conversion_kernel(
    DeviceTensorView source, std::uint64_t element_count, std::uint16_t *result,
    std::uint32_t *nonfinite_status) {
  const std::uint64_t logical_index = launched_element();
  if (logical_index >= element_count) {
    return;
  }
  const float value =
      source.values[logical_storage_index(logical_index, source)];
  record_nonfinite(value,
                   status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                   nonfinite_status);
  const std::uint16_t stored = store_bf16_round_to_nearest_even(value);
  result[logical_index] = stored;
  record_nonfinite(
      load_bf16(stored),
      status_mask(NonFiniteDeviceStatusBit::dtype_conversion_nonfinite),
      nonfinite_status);
}

__global__ void device_bf16_dtype_copy_kernel(DeviceBf16TensorView source,
                                              std::uint64_t element_count,
                                              std::uint16_t *result,
                                              std::uint32_t *nonfinite_status) {
  const std::uint64_t logical_index = launched_element();
  if (logical_index >= element_count) {
    return;
  }
  const std::uint16_t code =
      source.codes[logical_storage_index(logical_index, source)];
  record_nonfinite(load_bf16(code),
                   status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                   nonfinite_status);
  result[logical_index] = code;
}

struct VectorScanBounds final {
  std::uint64_t vector_count;
  std::uint64_t element_count;
};

__device__ inline bool bf16_code_is_nonfinite(std::uint16_t code) noexcept {
  return (code & 0x7F80U) == 0x7F80U;
}

__device__ inline bool bf16_pair_is_nonfinite(std::uint32_t packed) noexcept {
  const auto low = static_cast<std::uint16_t>(packed & 0xFFFFU);
  const auto high = static_cast<std::uint16_t>(packed >> 16U);
  return bf16_code_is_nonfinite(low) || bf16_code_is_nonfinite(high);
}

__device__ inline bool fp32_bits_are_nonfinite(std::uint32_t bits) noexcept {
  return (bits & 0x7F80'0000U) == 0x7F80'0000U;
}

struct alignas(16) ScanChunk128 final {
  std::array<std::uint32_t, 4U> words{};
};
static_assert(sizeof(ScanChunk128) == 16U);
static_assert(std::is_trivially_copyable_v<ScanChunk128>);

template <typename Scalar>
__device__ inline ScanChunk128
load_aligned_128bit_chunk(const Scalar *base,
                          std::uint64_t chunk_index) noexcept {
  constexpr std::uint64_t elements_per_chunk =
      sizeof(ScanChunk128) / sizeof(Scalar);
  ScanChunk128 chunk{};
  // Host launcher verifies 16-byte alignment of `base`; copying 16 raw bytes
  // from the scalar element address avoids object-aliasing while lowering to
  // one 128-bit load.
  const void *const aligned_source =
      __builtin_assume_aligned(&base[chunk_index * elements_per_chunk], 16U);
  __builtin_memcpy(&chunk, aligned_source, sizeof(ScanChunk128));
  return chunk;
}

struct FiniteScanRoles final {
  const char *vector_occupancy;
  const char *vector_grid;
  const char *scalar_occupancy;
  const char *scalar_grid;
};

struct Bf16FiniteScanTraits final {
  using Scalar = std::uint16_t;
  static constexpr std::uint32_t nonfinite_mask =
      status_mask(NonFiniteDeviceStatusBit::input_nonfinite);

  __device__ static bool word_is_nonfinite(std::uint32_t word) noexcept {
    return bf16_pair_is_nonfinite(word);
  }

  __device__ static bool scalar_is_nonfinite(Scalar value) noexcept {
    return bf16_code_is_nonfinite(value);
  }
};

struct Fp32FiniteScanTraits final {
  using Scalar = float;
  static constexpr std::uint32_t nonfinite_mask =
      status_mask(NonFiniteDeviceStatusBit::input_nonfinite) |
      status_mask(NonFiniteDeviceStatusBit::dtype_conversion_nonfinite);

  __device__ static bool word_is_nonfinite(std::uint32_t word) noexcept {
    return fp32_bits_are_nonfinite(word);
  }

  __device__ static bool scalar_is_nonfinite(Scalar value) noexcept {
    return fp32_bits_are_nonfinite(std::bit_cast<std::uint32_t>(value));
  }
};

template <typename Traits>
__global__ void
device_finite_scan_vec128_kernel(const typename Traits::Scalar *values,
                                 VectorScanBounds bounds,
                                 std::uint32_t *nonfinite_status) {
  constexpr std::uint64_t elements_per_chunk =
      sizeof(ScanChunk128) / sizeof(typename Traits::Scalar);
  const std::uint64_t index = launched_element();
  bool nonfinite = false;
  if (index < bounds.vector_count) {
    const ScanChunk128 chunk = load_aligned_128bit_chunk(values, index);
    const std::uint32_t flags =
        static_cast<std::uint32_t>(Traits::word_is_nonfinite(chunk.words[0U])) |
        static_cast<std::uint32_t>(Traits::word_is_nonfinite(chunk.words[1U])) |
        static_cast<std::uint32_t>(Traits::word_is_nonfinite(chunk.words[2U])) |
        static_cast<std::uint32_t>(Traits::word_is_nonfinite(chunk.words[3U]));
    nonfinite = flags != 0U;
  } else {
    const std::uint64_t scalar_index =
        (bounds.vector_count * elements_per_chunk) +
        (index - bounds.vector_count);
    if (scalar_index >= bounds.element_count) {
      return;
    }
    nonfinite = Traits::scalar_is_nonfinite(values[scalar_index]);
  }
  if (nonfinite) {
    atomicOr(nonfinite_status, Traits::nonfinite_mask);
  }
}

template <typename Traits>
__global__ void
device_finite_scan_scalar_kernel(const typename Traits::Scalar *values,
                                 std::uint64_t element_count,
                                 std::uint32_t *nonfinite_status) {
  const std::uint64_t index = launched_element();
  if (index >= element_count) {
    return;
  }
  if (Traits::scalar_is_nonfinite(values[index])) {
    atomicOr(nonfinite_status, Traits::nonfinite_mask);
  }
}

[[nodiscard]] bool is_16byte_aligned(const void *pointer) noexcept {
  return (std::bit_cast<std::uintptr_t>(pointer) & 15U) == 0U;
}

template <typename Traits>
void launch_device_finite_scan(const typename Traits::Scalar *values,
                               std::uint64_t element_count,
                               std::uint32_t *nonfinite_status,
                               hipStream_t stream,
                               const FiniteScanRoles &roles) {
  constexpr std::uint64_t elements_per_chunk =
      sizeof(ScanChunk128) / sizeof(typename Traits::Scalar);
  if (element_count == 0U) {
    return;
  }
  if (is_16byte_aligned(values) && element_count >= elements_per_chunk) {
    const std::uint64_t vector_count = element_count / elements_per_chunk;
    const std::uint64_t tail_count =
        element_count - (vector_count * elements_per_chunk);
    launch_occupancy_element_kernel<device_finite_scan_vec128_kernel<Traits>>(
        {
            .element_count = vector_count + tail_count,
            .occupancy_role = roles.vector_occupancy,
            .grid_role = roles.vector_grid,
        },
        stream, values,
        VectorScanBounds{
            .vector_count = vector_count,
            .element_count = element_count,
        },
        nonfinite_status);
    return;
  }
  launch_occupancy_element_kernel<device_finite_scan_scalar_kernel<Traits>>(
      {
          .element_count = element_count,
          .occupancy_role = roles.scalar_occupancy,
          .grid_role = roles.scalar_grid,
      },
      stream, values, element_count, nonfinite_status);
}

} // namespace

void launch_device_dtype_conversion(DeviceTensorView source,
                                    std::uint64_t element_count, float *result,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream) {
  if (element_count == 0U) {
    return;
  }
  launch_occupancy_element_kernel<device_dtype_conversion_kernel>(
      {
          .element_count = element_count,
          .occupancy_role = "dtype conversion",
          .grid_role = "dtype-conversion elements",
      },
      stream, source, element_count, result, nonfinite_status);
}

void launch_device_bf16_dtype_conversion(DeviceTensorView source,
                                         std::uint64_t element_count,
                                         std::uint16_t *result,
                                         std::uint32_t *nonfinite_status,
                                         hipStream_t stream) {
  if (element_count == 0U) {
    return;
  }
  launch_occupancy_element_kernel<device_bf16_dtype_conversion_kernel>(
      {
          .element_count = element_count,
          .occupancy_role = "BF16 dtype conversion",
          .grid_role = "BF16 dtype-conversion elements",
      },
      stream, source, element_count, result, nonfinite_status);
}

void launch_device_bf16_dtype_copy(DeviceBf16TensorView source,
                                   std::uint64_t element_count,
                                   std::uint16_t *result,
                                   std::uint32_t *nonfinite_status,
                                   hipStream_t stream) {
  if (element_count == 0U) {
    return;
  }
  launch_occupancy_element_kernel<device_bf16_dtype_copy_kernel>(
      {
          .element_count = element_count,
          .occupancy_role = "BF16 dtype copy",
          .grid_role = "BF16 dtype-copy elements",
      },
      stream, source, element_count, result, nonfinite_status);
}

void launch_device_bf16_finite_scan(const std::uint16_t *codes,
                                    std::uint64_t element_count,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream) {
  launch_device_finite_scan<Bf16FiniteScanTraits>(
      codes, element_count, nonfinite_status, stream,
      {
          .vector_occupancy = "BF16 finite scan",
          .vector_grid = "BF16 finite-scan chunks",
          .scalar_occupancy = "BF16 finite scan scalar",
          .scalar_grid = "BF16 finite-scan scalar elements",
      });
}

void launch_device_fp32_finite_scan(const float *values,
                                    std::uint64_t element_count,
                                    std::uint32_t *nonfinite_status,
                                    hipStream_t stream) {
  launch_device_finite_scan<Fp32FiniteScanTraits>(
      values, element_count, nonfinite_status, stream,
      {
          .vector_occupancy = "FP32 finite scan",
          .vector_grid = "FP32 finite-scan chunks",
          .scalar_occupancy = "FP32 finite scan scalar",
          .scalar_grid = "FP32 finite-scan scalar elements",
      });
}

} // namespace kamerton::hip::backend::detail
