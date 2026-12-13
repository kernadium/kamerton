#pragma once

#include <string>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/hip/optimizer/reset.hpp"

namespace kamerton::hip::runner::detail {

/**
 * Composition adapter from the engine-owned PRNG-001 materialization
 * (engine::materialize_neuron_reset_weights) to the optimizer's reset material
 * port. Before drawing any value it authenticates the exact request the
 * optimizer derived (configuration identity and digest, current generation,
 * parameter seed, initialization lineage and the operative PRNG-001 identity)
 * against the admitted request; the optimizer then authenticates the echo,
 * names, axes, extents and payload digests of every returned slice.
 */
class EngineResetMaterial final
    : public optimizer::OptimizerResetMaterialProvider {
public:
  EngineResetMaterial(
      const configuration::AdmittedConfiguration &configuration,
      const configuration::AuthenticatedInitializationRecord &initialization,
      std::string current_generation);

  [[nodiscard]] optimizer::OptimizerResetMaterialResult materialize(
      const optimizer::OptimizerResetMaterialRequest &request) const override;

private:
  void
  authenticate(const optimizer::OptimizerResetMaterialRequest &request) const;

  const configuration::AdmittedConfiguration *configuration_;
  const configuration::AuthenticatedInitializationRecord *initialization_;
  std::string current_generation_;
};

} // namespace kamerton::hip::runner::detail
