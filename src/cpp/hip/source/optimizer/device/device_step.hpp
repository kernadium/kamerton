#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "device_port.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/hip/optimizer/step.hpp"

/**
 * The optimizer-host half of the cpp_hip device-resident optimizer (ARCH-001
 * optimizer_device_ports, optimizer_host role): it derives the complete
 * state inventory, uniform patterns, program requests, freeze and cohort policy
 * and candidate acceptance from OPT-STATE-001 and OPT-AGE-001, and reaches
 * the device only through the typed port. It imports neither a vendor runtime
 * nor the device-program implementation.
 */
namespace kamerton::hip::optimizer {

/** Device views of one parameter's binary32 moments. */
struct DeviceBinary32Moments final {
  device_port::DeviceView first_moment;
  device_port::DeviceView second_moment;
};

/** Device views of one parameter's q8 codes and block scales. */
struct DeviceQ8Moments final {
  device_port::DeviceView first_moment_code;
  device_port::DeviceView first_moment_scale;
  device_port::DeviceView second_moment_code;
  device_port::DeviceView second_moment_scale;
};

using DeviceMomentViews = std::variant<DeviceBinary32Moments, DeviceQ8Moments>;

/** The authenticated q8 codebooks, device-resident for hybrid programs. */
struct DeviceQ8Codebooks final {
  device_port::DeviceView signed_first_moment;
  device_port::DeviceView unsigned_second_moment;
};

/**
 * Complete device-resident optimizer state in GRAPH-001 parameter order:
 * every moment, code, scale and both OPT-AGE-001 product vectors live on the
 * device. update_count is host receipt metadata only; no program receives it.
 */
struct DeviceOptimizerState final {
  configuration::OptimizerVariant optimizer_variant;
  std::vector<DeviceMomentViews> moments;
  device_port::DeviceView first_beta_product;
  device_port::DeviceView second_beta_product;
  std::optional<DeviceQ8Codebooks> codebooks;
  std::uint64_t update_count;
};

/** Borrowed live parameter and gradient views in parameter-registry order. */
struct DeviceParameterGradientViews final {
  std::vector<device_port::DeviceView> parameters;
  std::vector<device_port::DeviceView> gradients;
};

/** The private candidate of one device apply: fresh parameter views and fresh
 * state that alias no live input. Nothing is adopted or published. */
struct DeviceOptimizerStepCandidate final {
  std::vector<device_port::DeviceView> parameters;
  DeviceOptimizerState state;
};

/** Uploads one complete authenticated host state: the explicit
 * state-admission boundary, validated exactly like a host apply's input. */
[[nodiscard]] DeviceOptimizerState
admit_state_on_device(const configuration::AdmittedConfiguration &configuration,
                      const engine::ParameterRegistry &parameters,
                      const OptimizerState &state,
                      device_port::OptimizerDevicePort &port);

/** Fresh OPT-STATE-001 state materialized by uniform device fills only. */
[[nodiscard]] DeviceOptimizerState create_state_on_device(
    const configuration::AdmittedConfiguration &configuration,
    device_port::OptimizerDevicePort &port);

/** The request-local freeze authority as one mask byte per update cohort. */
[[nodiscard]] device_port::DeviceView admit_freeze_selection_on_device(
    const configuration::ModelConfiguration &model_configuration,
    const OptimizerFreezeSelection &selection,
    device_port::OptimizerDevicePort &port);

/** One atomic device apply: advances every active cohort's products once,
 * then updates every parameter from its live views into fresh candidates.
 * Refuses before any program runs when update_count would wrap. */
[[nodiscard]] DeviceOptimizerStepCandidate
apply_step_on_device(const configuration::AdmittedConfiguration &configuration,
                     const DeviceParameterGradientViews &views,
                     const DeviceOptimizerState &state,
                     const device_port::DeviceView &frozen_cohorts,
                     device_port::OptimizerDevicePort &port);

/** Downloads a candidate for checkpoint publication and accepts it exactly as
 * the host apply does: generation derivation, registry and state validation. */
[[nodiscard]] OptimizerStepCandidate
publish_device_step(const configuration::AdmittedConfiguration &configuration,
                    const OptimizerStepContentIdentities &content,
                    const engine::ParameterRegistry &source_parameters,
                    const OptimizerState &source_state,
                    const OptimizerFreezeSelection &selection,
                    const DeviceOptimizerStepCandidate &candidate,
                    device_port::OptimizerDevicePort &port);

/** Advances the authenticated private sequence lineage without reading live
 * parameter or state payloads. The sequence starts only after state admission.
 */
[[nodiscard]] engine::ParameterGenerationIdentity device_update_generation(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterGenerationIdentity &source_generation,
    std::uint64_t source_update_count,
    const OptimizerFreezeSelection &selection);

/** Publishes only the final candidate of a complete resident sequence. The
 * caller retains its authenticated start and private per-step lineage. */
[[nodiscard]] OptimizerStepCandidate publish_device_sequence(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &source_parameters,
    const OptimizerState &source_state,
    const DeviceOptimizerStepCandidate &candidate,
    const engine::ParameterGenerationIdentity &next_generation,
    std::uint64_t step_count, device_port::OptimizerDevicePort &port);

} // namespace kamerton::hip::optimizer
