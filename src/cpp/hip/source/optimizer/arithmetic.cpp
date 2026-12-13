#include "optimizer_internal.hpp"

#include <cmath>
#include <string>
#include <string_view>

#include "kamerton/determinism/strict_scalar_math.hpp"

namespace kamerton::hip::optimizer::detail {

namespace {

[[nodiscard]] float checked(float value, std::string_view role) {
  if (!std::isfinite(value)) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value,
                         std::string(role) + " is nonfinite");
  }
  return value;
}

} // namespace

[[gnu::noinline]] float multiply_binary32(float left, float right) {
  return checked(left * right, "optimizer multiplication");
}

float divide_binary32(float numerator, float denominator) {
  try {
    return checked(determinism::strict_divide(numerator, denominator),
                   "optimizer division");
  } catch (const determinism::StrictScalarMathError &error) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value, error.what());
  }
}

void require_finite(float value, std::string_view role) {
  static_cast<void>(checked(value, role));
}

} // namespace kamerton::hip::optimizer::detail
