#include "doctest/doctest.h"

#include "reset_process_test_support.hpp"

using namespace kamerton::hip::runner::reset_process_test_support;

TEST_CASE("Should preserve exact domain framing when reset slice digests are "
          "computed") {
  // Given: independently framed one-element fp32 slices with explicit values.
  const std::array up{2.0F};
  const std::array gate{3.0F};
  const std::array down{4.0F};
  // When: the helper hashes the current domain, including its intentional NUL.
  // Then: exact whole-frame digests match the independently retained KATs.
  CHECK(slice_digest("blocks.00000000.up_projection.weight", up) ==
        "53a9fc67b95dfce24f6d82d06768d512bf4392d2d9415cd3ff9e1f5972305472");
  CHECK(slice_digest("blocks.00000000.gate_projection.weight", gate) ==
        "2af704acc1f2fa4348d8f76f2bd249123b4b2136587eb2e8b3aecdc21f0ec202");
  CHECK(slice_digest("blocks.00000000.down_projection.weight", down) ==
        "b5859cf6e9c37458ef771eef95319851ac841794065ca2920dfebad86e59972e");
}
