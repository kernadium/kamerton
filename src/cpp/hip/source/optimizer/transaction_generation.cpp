#include "optimizer_internal.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

void append(cryptography::Sha256 &hash, std::string_view value) {
  hash.update(std::as_bytes(std::span(value.data(), value.size())));
  constexpr std::array<std::byte, 1U> separator{std::byte{0}};
  hash.update(separator);
}

} // namespace

engine::ParameterGenerationIdentity derive_update_generation(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterGenerationIdentity &source_generation,
    std::uint64_t source_update_count,
    const OptimizerFreezeSelection &selection) {
  if (!lowercase_sha256(content.input_sha256) ||
      !lowercase_sha256(content.target_sha256) ||
      (content.freeze_selection_sha256.has_value() &&
       !lowercase_sha256(*content.freeze_selection_sha256)) ||
      (!selection.update_cohort_ordinals().empty() &&
       !content.freeze_selection_sha256.has_value())) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer transaction content authority is invalid");
  }
  cryptography::Sha256 hash;
  // cpp_hip-private deterministic transaction law; this is not a universal
  // engine formula. Source freshness plus authenticated original content keeps
  // all-frozen updates distinct while isolated/composed routes agree and
  // relocations remain irrelevant. Payload fingerprints and state content
  // identities are authenticated independently, not read back between resident
  // steps to derive semantic freshness (PROTOCOL-001
  // phase_identity_projection).
  append(hash, "kamerton:cpp_hip:optimizer-generation:1");
  append(hash, configuration.configuration_sha256());
  append(hash, source_generation.value());
  append(hash, std::to_string(source_update_count));
  append(hash, content.input_sha256);
  append(hash, content.target_sha256);
  append(hash, content.freeze_selection_sha256
                   ? std::string_view(*content.freeze_selection_sha256)
                   : std::string_view("absent"));
  for (const auto ordinal : selection.update_cohort_ordinals()) {
    append(hash, std::to_string(ordinal));
  }
  return engine::ParameterGenerationIdentity(hash.finalize_hex());
}

engine::ParameterGenerationIdentity derive_update_generation(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    const OptimizerFreezeSelection &selection) {
  if (parameters.generation_identity().value() !=
      state.parameter_generation_identity().value()) {
    throw OptimizerError(OptimizerErrorCode::parameter_generation_mismatch,
                         "optimizer transaction source generations differ");
  }
  return derive_update_generation(
      configuration, content, parameters.generation_identity(),
      state.cohort_ages().update_count(), selection);
}

} // namespace kamerton::hip::optimizer::detail
