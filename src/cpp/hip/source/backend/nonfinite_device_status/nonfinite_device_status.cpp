#include "nonfinite_device_status.hpp"

#include <string>

#include "kamerton/dtypes/finite_validation.hpp"

namespace kamerton::hip::backend::detail {

void require_clean_nonfinite_device_status(std::uint32_t status) {
  if (status != 0U) {
    throw dtypes::NonFiniteError(
        "ordinary HIP operation store became nonfinite; status mask " +
        std::to_string(status));
  }
}

} // namespace kamerton::hip::backend::detail
