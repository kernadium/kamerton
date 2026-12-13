#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

#include "../../source/backend/device_storage/device_compute_pointer.hpp"

namespace {
namespace detail = kamerton::hip::backend::detail;

TEST_CASE("Should round BF16 compute stores once when ties select even codes") {
  // Given: even/odd ties, adjacent values, a subnormal and signed zero.
  const std::array<std::uint32_t, 6U> sources{0x3F80'8000U, 0x3F81'8000U,
                                              0x3F80'8001U, 0x3F80'7FFFU,
                                              0x0001'0000U, 0x8000'0000U};
  const std::array<std::uint16_t, 6U> expected{0x3F80U, 0x3F82U, 0x3F81U,
                                               0x3F80U, 0x0001U, 0x8000U};
  std::array<std::uint16_t, 6U> codes{};
  const detail::DeviceComputeWritePointer output(
      codes.data(), detail::ComputeStorage::bfloat16);
  // When: the same graph-store accessor writes each source.
  for (std::size_t index = 0U; index < sources.size(); ++index) {
    output[index] = std::bit_cast<float>(sources[index]);
  }
  // Then: ties and widening preserve the actual BF16 store exactly.
  CHECK(codes == expected);
  const detail::DeviceComputeReadPointer input(output);
  for (std::size_t index = 0U; index < codes.size(); ++index) {
    CHECK(std::bit_cast<std::uint32_t>(input[index]) ==
          static_cast<std::uint32_t>(expected[index]) << 16U);
  }
}

TEST_CASE(
    "Should preserve FP32 stores when the shared accessor selects binary32") {
  // Given: values which BF16 would narrow and a signed zero.
  const std::array<std::uint32_t, 3U> words{0x3F80'8001U, 0x0000'0001U,
                                            0x8000'0000U};
  std::array<float, 3U> values{};
  const detail::DeviceComputeWritePointer output(values.data());
  // When: the dtype-parameterized store selects binary32 storage.
  for (std::size_t index = 0U; index < words.size(); ++index) {
    output[index] = std::bit_cast<float>(words[index]);
  }
  // Then: no BF16 rounding alters the stored words.
  const detail::DeviceComputeReadPointer input(output);
  CHECK(input.storage() == detail::ComputeStorage::binary32);
  for (std::size_t index = 0U; index < words.size(); ++index) {
    CHECK(std::bit_cast<std::uint32_t>(input[index]) == words[index]);
  }
}

TEST_CASE(
    "Should expose nonfinite BF16 stores when finite overflow rounds out") {
  // Given: maximum FP32 and a quiet NaN.
  std::array<std::uint16_t, 2U> codes{};
  const detail::DeviceComputeWritePointer output(
      codes.data(), detail::ComputeStorage::bfloat16);
  // When: compute-store conversion rounds those values.
  output[0U] = std::numeric_limits<float>::max();
  output[1U] = std::numeric_limits<float>::quiet_NaN();
  // Then: the device finite-store checks can see the stored infinity/NaN.
  CHECK(codes[0U] == 0x7F80U);
  CHECK(codes[1U] == 0x7FC0U);
}
} // namespace
