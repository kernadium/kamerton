#include "kamerton/kokkos/optimizer/step.hpp"

#include <algorithm>
#include <utility>

namespace kamerton::kokkos::optimizer {

OptimizerTransactionIdentity::OptimizerTransactionIdentity(std::string sha256)
    : sha256_(std::move(sha256)) {
  if (sha256_.size() != 64U || !std::ranges::all_of(sha256_, [](char value) {
        return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
      })) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "optimizer transaction identity is not a canonical SHA-256");
  }
}

} // namespace kamerton::kokkos::optimizer
