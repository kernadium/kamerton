#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace kamerton::test::q8_hard_cases {
struct HardCase;
}

namespace kamerton::hip::backend::q8_hard_case_test {

struct DeviceResult final {
  std::vector<std::uint8_t> codes;
  float scale;
  std::vector<float> decoded;
  std::uint32_t status;
};

[[nodiscard]] DeviceResult
run_device_hard_case(const kamerton::test::q8_hard_cases::HardCase &hard_case,
                     hipStream_t stream);

} // namespace kamerton::hip::backend::q8_hard_case_test
