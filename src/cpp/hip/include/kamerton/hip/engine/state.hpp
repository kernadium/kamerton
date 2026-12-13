#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::engine {

class InitializedEngine;

/** Consumes an admitted working-memory parameter registry without
 * serialization. Complete model inventory validation precedes atomic adoption.
 */
void adopt_parameters(InitializedEngine &engine, ParameterRegistry parameters);

/** Model/workload-derived ceiling before loading an external native cache. */
[[nodiscard]] tensorpack::ResourceBudget activation_cache_resource_budget(
    const configuration::ModelConfiguration &model,
    const configuration::WorkloadConfiguration &workload);

/** Validates the native activation-cache inventory, dtypes, shapes, finite
 * payloads, and parameter consistency after the runner authenticates the
 * enclosing producer snapshot and its source generation. */
void validate_activation_cache(const InitializedEngine &engine,
                               const tensorpack::TensorPack &pack,
                               const ParameterGenerationIdentity &generation,
                               std::string_view batch_identity);

/** Declared parameter-state identity under caller-authenticated producer
 * authority. Loading independently checks the exact payload and parameter
 * fingerprint.
 */
class EngineStateArtifact final
    : public ::kamerton::configuration::EngineStateArtifactBase<
          ParameterGenerationIdentity, EngineError,
          EngineErrorCode::invalid_state_sha256> {
public:
  EngineStateArtifact(std::uint64_t byte_count, std::string sha256,
                      ParameterGenerationIdentity parameter_generation,
                      std::string parameter_fingerprint_sha256);

  [[nodiscard]] const std::string &
  parameter_fingerprint_sha256() const & noexcept {
    return fingerprint_text();
  }
  [[nodiscard]] const std::string &
  parameter_fingerprint_sha256() const && = delete;
};

using EngineStateDump =
    ::kamerton::configuration::BasicEngineStateDump<EngineStateArtifact>;

/** Projects the complete engine-owned parameter registry to TensorPack. */
[[nodiscard]] EngineStateDump dump_state(const InitializedEngine &engine);

/** Projects a validated native candidate without inventing a new generation. */
[[nodiscard]] EngineStateDump
dump_state(const configuration::ModelConfiguration &model,
           const ParameterRegistry &parameters);

/** Authenticates exact bytes/fingerprint and atomically adopts the declared
 * producer generation. The caller authenticates the enclosing producer
 * report/snapshot before this native seam.
 */
void load_state(InitializedEngine &engine, std::span<const std::byte> bytes,
                const EngineStateArtifact &artifact);

} // namespace kamerton::hip::engine
