#include <cstddef>

#include "kamerton/hip/optimizer/step.hpp"
#include "optimizer_internal.hpp"

namespace kamerton::hip::optimizer {

std::size_t
update_cohort_count(const configuration::ModelConfiguration &model) {
  return detail::cohort_count(model);
}

} // namespace kamerton::hip::optimizer
