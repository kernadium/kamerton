#pragma once

#include <cstdint>
#include <stdexcept>

namespace kamerton::dtypes {

struct Binary64Bits final {};
struct Binary32Bits final {};
struct BFloat16Bits final {};

/** Typed NUMERICS-001 refusal for a non-finite source or result. */
class NonFiniteError final : public std::domain_error {
public:
  using std::domain_error::domain_error;
};

/** Accepts finite IEEE-754 binary64 storage bits. */
void validate_finite(std::uint64_t bits, Binary64Bits /*unused*/);

/** Accepts finite IEEE-754 binary32 storage bits. */
void validate_finite(std::uint32_t bits, Binary32Bits /*unused*/);

/** Accepts finite bfloat16 storage bits. */
void validate_finite(std::uint16_t bits, BFloat16Bits /*unused*/);

} // namespace kamerton::dtypes
