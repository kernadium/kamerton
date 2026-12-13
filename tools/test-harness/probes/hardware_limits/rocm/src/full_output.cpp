#include "roof_probe/full_output.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

#include "roof_probe/errors.hpp"
#include "roof_probe/sha256.hpp"
#include "roof_probe/statistics.hpp"

namespace kamerton::roof_probe {
namespace {

[[nodiscard]] std::vector<std::byte>
uniform_output(const ProbeSettings &settings, const bool poisoned) {
  if (settings.output_format != "fp32" && settings.output_format != "bf16") {
    throw ProbeError("full-output witness requires FP32 or BF16 output");
  }
  if (settings.compute_dimensions.contraction > (1U << 24U)) {
    throw ProbeError(
        "full-output witness exceeds the exact FP32 integer sum range");
  }
  const float result =
      static_cast<float>(settings.compute_dimensions.contraction);
  const std::uint32_t wide_bits = std::bit_cast<std::uint32_t>(result);
  const std::uint32_t rounded = wide_bits + 0x7fffU + ((wide_bits >> 16U) & 1U);
  const std::uint16_t narrow_bits =
      // derived: bfloat16 quiet NaN poison; changing poison changes the
      // overwrite witness, not its acceptance tolerance or measured workload.
      poisoned ? 0x7fc1U : static_cast<std::uint16_t>(rounded >> 16U);
  // derived: binary32 quiet NaN poison with the same overwrite-only purpose.
  const std::uint32_t output_bits = poisoned ? 0x7fc00001U : wide_bits;
  const std::size_t element_bytes = settings.output_format == "bf16" ? 2U : 4U;
  const std::uint64_t factors[] = {
      settings.compute_dimensions.rows,
      settings.compute_dimensions.columns,
      element_bytes,
  };
  const std::uint64_t count = checked_product(factors);
  if (count > std::numeric_limits<std::size_t>::max()) {
    throw ProbeError("full-output witness exceeds the host address range");
  }
  std::vector<std::byte> bytes(static_cast<std::size_t>(count));
  for (std::size_t offset = 0; offset < bytes.size(); offset += element_bytes) {
    if (element_bytes == 2U) {
      std::memcpy(bytes.data() + offset, &narrow_bits, element_bytes);
    } else {
      std::memcpy(bytes.data() + offset, &output_bits, element_bytes);
    }
  }
  return bytes;
}

} // namespace

std::vector<std::byte> expected_compute_output(const ProbeSettings &settings) {
  return uniform_output(settings, false);
}

std::vector<std::byte> poisoned_compute_output(const ProbeSettings &settings) {
  return uniform_output(settings, true);
}

std::string require_complete_output(const std::span<const std::byte> observed,
                                    const std::span<const std::byte> expected) {
  if (observed.size() != expected.size() || observed.empty()) {
    throw ProbeError(
        "full-output witness has missing or crossed output extent");
  }
  const std::string digest = sha256_bytes(observed);
  if (digest != sha256_bytes(expected)) {
    throw ProbeError("timed sample failed its complete-output SHA-256 witness");
  }
  return digest;
}

} // namespace kamerton::roof_probe
