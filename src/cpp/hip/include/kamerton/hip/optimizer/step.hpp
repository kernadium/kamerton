#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/state.hpp"

namespace kamerton::hip::optimizer {
namespace detail {
class OptimizerStateAccess;
}

/** Caller-authenticated original input/target and optional freeze artifact
 * content. Role spelling, paths and whole-verb request identity never derive
 * freshness.
 */
struct OptimizerStepContentIdentities final {
  std::string input_sha256;
  std::string target_sha256;
  std::optional<std::string> freeze_selection_sha256;
};

/** Exact sorted union of complete OPT-AGE-001 update cohorts to freeze. */
using OptimizerFreezeSelection =
    ::kamerton::configuration::BasicFreezeSelection<
        OptimizerError, OptimizerErrorCode::invalid_freeze_selection>;

/** Private complete parameter/state candidate from one atomic optimizer apply.
 */
class OptimizerStepCandidate final
    : public ::kamerton::configuration::BasicOptimizerStepCandidateBase<
          engine::ParameterRegistry, OptimizerState> {
public:
  /** Transfers the already validated owned candidate without an artifact
   * round-trip. Consumption is only available on an expiring candidate. */
  [[nodiscard]] std::pair<engine::ParameterRegistry, OptimizerState>
  release() && noexcept {
    return {std::move(*this).take_parameter_registry(),
            std::move(*this).take_optimizer_state()};
  }

private:
  friend class detail::OptimizerStateAccess;
  using BasicOptimizerStepCandidateBase::BasicOptimizerStepCandidateBase;
};

/** Complete OPT-AGE-001 update-cohort count of the configured parameter plan:
 * 2*model_width + block_count*(model_width+intermediate_width) + output_width
 * with checked arithmetic. Request-local freeze ordinals must be below it.
 */
[[nodiscard]] std::size_t
update_cohort_count(const configuration::ModelConfiguration &model);

} // namespace kamerton::hip::optimizer
