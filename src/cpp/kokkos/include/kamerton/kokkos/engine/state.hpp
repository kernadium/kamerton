#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"

namespace kamerton::kokkos::engine {

class InitializedEngine;

/** Complete authenticated identity of one configured parameter checkpoint. */
class EngineStateArtifact final
    : public ::kamerton::configuration::EngineStateArtifactBase<
          ParameterGenerationIdentity, EngineError,
          EngineErrorCode::invalid_state_sha256> {
public:
  EngineStateArtifact(std::uint64_t byte_count, std::string sha256,
                      ParameterGenerationIdentity parameter_generation,
                      std::string parameter_fingerprint,
                      configuration::ModelConfiguration model_configuration);

  [[nodiscard]] const std::string &parameter_fingerprint() const & noexcept {
    return fingerprint_text();
  }
  [[nodiscard]] const std::string &parameter_fingerprint() const && = delete;
  [[nodiscard]] const configuration::ModelConfiguration &
  model_configuration() const & noexcept {
    return model_configuration_;
  }
  [[nodiscard]] const configuration::ModelConfiguration &
  model_configuration() const && = delete;

private:
  configuration::ModelConfiguration model_configuration_;
};

using EngineStateDump =
    ::kamerton::configuration::BasicEngineStateDump<EngineStateArtifact>;

/** Captures the exact resident generation as a bounded canonical TensorPack. */
[[nodiscard]] EngineStateDump dump_state(const InitializedEngine &engine);

/** Authenticates and atomically adopts one complete fresh resident generation.
 */
void load_state(InitializedEngine &engine, std::span<const std::byte> bytes,
                const EngineStateArtifact &artifact);

} // namespace kamerton::kokkos::engine
