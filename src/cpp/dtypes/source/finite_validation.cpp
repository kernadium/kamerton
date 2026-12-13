#include "kamerton/dtypes/finite_validation.hpp"

namespace kamerton::dtypes {
namespace {

template <typename Bits>
void require_exponent_is_not_all_ones(Bits bits, Bits exponent_mask,
                                      const char *message) {
  if ((bits & exponent_mask) == exponent_mask) {
    throw NonFiniteError(message);
  }
}

} // namespace

void validate_finite(std::uint64_t bits, Binary64Bits /*unused*/) {
  require_exponent_is_not_all_ones(bits, std::uint64_t{0x7ff0'0000'0000'0000},
                                   "binary64 value must be finite");
}

void validate_finite(std::uint32_t bits, Binary32Bits /*unused*/) {
  require_exponent_is_not_all_ones(bits, std::uint32_t{0x7f80'0000},
                                   "binary32 value must be finite");
}

void validate_finite(std::uint16_t bits, BFloat16Bits /*unused*/) {
  require_exponent_is_not_all_ones(bits, std::uint16_t{0x7f80},
                                   "bfloat16 value must be finite");
}

} // namespace kamerton::dtypes
