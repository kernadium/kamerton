#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem> // Parse libstdc++ format attributes before HIP defines __noinline__.

#include "../../../../test/q8_hard_case_test_support.hpp"
#include "../../../../test/tensor_value_test_support.hpp"
#include "backend/hip_device/hip_device_resources.hpp"
#include "doctest/doctest.h"
#include "hip_q8_hard_case_device.hpp"
#include "optimizer/device/device_port.hpp"

namespace kamerton::hip::backend::q8_hard_case_test {

TEST_CASE("Should match every shared Q8 hard case when the device codec runs") {
  // Given: 18 encode rows and six decode-only rows from this checkout.
  const auto cases = kamerton::test::q8_hard_cases::load_hard_cases();
  REQUIRE(cases.size() == 24U);
  const detail::Stream stream;
  std::size_t encode_count = 0U;
  std::size_t encoded_codes = 0U;
  std::size_t decoded_words = 0U;
  for (const auto &hard_case : cases) {
    CAPTURE(hard_case.id);
    const auto block_size = optimizer::device_port::q8_block_element_count;
    REQUIRE(hard_case.expected_codes.size() == block_size);
    REQUIRE(hard_case.expected_decoded_words.size() == block_size);
    if (hard_case.is_encode) {
      REQUIRE(hard_case.input_words.size() == block_size);
    }

    // When: gfx1151 runs the production encoder and unselected reset decoder.
    const auto result = run_device_hard_case(hard_case, stream.get());

    // Then: encoded bytes and scale, and all decoded words, are exact.
    REQUIRE(result.status == 0U);
    if (hard_case.is_encode) {
      ++encode_count;
      CHECK(result.codes == hard_case.expected_codes);
      CHECK(std::bit_cast<std::uint32_t>(result.scale) ==
            hard_case.expected_scale_word);
      encoded_codes += result.codes.size();
    }
    kamerton::test::require_exact_binary32_words(
        result.decoded, hard_case.expected_decoded_words);
    decoded_words += result.decoded.size();
  }
  CHECK(encode_count == 18U);
  CHECK(encoded_codes == 4608U);
  CHECK(decoded_words == 6144U);
}

} // namespace kamerton::hip::backend::q8_hard_case_test
