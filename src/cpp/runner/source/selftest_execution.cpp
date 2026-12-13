#include "kamerton/runner/selftest_execution.hpp"

#include <type_traits>
#include <utility>
#include <variant>

#include "kamerton/determinism/value_vectors.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"

namespace kamerton::runner {
namespace protocol = contracts::protocol;

configuration::AdmittedConfiguration
admit_selftest_configuration(const artifacts::ArtifactPayload &source,
                             const protocol::detail::JsonValue &execution) {
  auto admitted =
      protocol::bind_selftest_configuration(source.bytes(), execution);
  if (!admitted.has_value()) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "initialization fixture configuration has no execution");
  }
  return std::move(*admitted);
}

namespace {

std::vector<std::byte>
initialize_fixture(const protocol::InitializationInputs &input,
                   std::span<const artifacts::ArtifactPayload> dependencies,
                   const protocol::detail::JsonValue &execution,
                   const SelftestAdmission &admission,
                   const CommonSelftestLeaves &leaves) {
  if (dependencies.size() != 2U) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "initialization fixture requires its two exact inputs");
  }
  constexpr std::string_view absent =
      "selected initialization fixture dependency is absent";
  const auto admitted = admit_selftest_configuration(
      admission.require_dependency(dependencies, input.configuration, absent),
      execution);
  return leaves.initialized_state(
      admitted, admission.require_dependency(
                    dependencies, input.initialization_input, absent));
}

// Value rows: the engine's primitives compute the words; the retained raw-word
// encoding packs them, BF16 words in two bytes and binary32 words in four.
std::vector<std::byte>
value_fixture(const protocol::ScalarConversionInputs &input,
              const CommonSelftestLeaves &leaves) {
  auto result = protocol::little_endian_words(
      leaves.bfloat16_words(input.bf16_source_words), 2U);
  const auto binary32 = protocol::little_endian_words(
      leaves.binary32_words(input.fp32_source_words), 4U);
  result.insert(result.end(), binary32.begin(), binary32.end());
  return result;
}

std::vector<std::byte>
value_fixture(const protocol::NormalConversionInputs &input,
              const CommonSelftestLeaves &leaves) {
  return protocol::little_endian_words(leaves.normal_words(input.word_pairs),
                                       4U);
}

std::vector<std::byte> value_fixture(const protocol::PermutationInputs &input,
                                     const CommonSelftestLeaves &leaves) {
  return protocol::little_endian_words(
      leaves.permutation_words(input.counter_key_words), 4U);
}

} // namespace

CommonSelftestLeaves
shared_value_common_selftest_leaves(std::vector<std::byte> (
    *initialized_state_leaf)(const configuration::AdmittedConfiguration &,
                             const artifacts::ArtifactPayload &)) noexcept {
  return {
      .initialized_state = initialized_state_leaf,
      .bfloat16_words =
          rounded_words<dtypes::BFloat16Bits, dtypes::round_scalar_words>,
      .binary32_words =
          rounded_words<dtypes::Binary32Bits, dtypes::round_scalar_words>,
      .normal_words = determinism::evaluate_normal_words,
      .permutation_words = determinism::evaluate_permutation_words,
  };
}

std::vector<std::byte> execute_common_selftest(
    std::span<const std::byte> fixture_bytes,
    const protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const protocol::detail::JsonValue &execution,
    const SelftestAdmission &admission, const CommonSelftestLeaves &leaves) {
  const auto decoded =
      protocol::decode_common_selftest_input(fixture_bytes, selected);
  admission.require_execution(execution);
  return std::visit(
      [&](const auto &input) -> std::vector<std::byte> {
        using Input = std::remove_cvref_t<decltype(input)>;
        if constexpr (std::is_same_v<Input, protocol::InitializationInputs>) {
          return initialize_fixture(input, dependencies, execution, admission,
                                    leaves);
        } else {
          if (!dependencies.empty()) {
            throw RunnerError(RunnerErrorCode::invalid_artifact,
                              "value fixture accepts no engine-state input");
          }
          return value_fixture(input, leaves);
        }
      },
      decoded);
}

AdmittedGraphSelftest
admit_graph_selftest(std::span<const std::byte> fixture_bytes,
                     const protocol::ArtifactReference &selected,
                     std::span<const artifacts::ArtifactPayload> dependencies,
                     const protocol::detail::JsonValue &execution,
                     const SelftestAdmission &admission) {
  const auto fixture =
      protocol::decode_graph_selftest_template(fixture_bytes, selected);
  admission.require_execution(execution);
  const auto route = protocol::detail::parse_requested_execution(execution);
  if (route.data_types().compute != fixture.numeric_mode ||
      route.data_types().storage != fixture.numeric_mode) {
    throw RunnerError(RunnerErrorCode::invalid_execution,
                      "graph fixture mode differs from selected execution");
  }
  if (dependencies.size() != 5U) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "graph fixture requires its manifest and four sources");
  }
  constexpr std::string_view absent = "selected graph fixture source is absent";
  const auto &manifest =
      admission.require_dependency(dependencies, fixture.case_manifest, absent);
  const auto sources =
      protocol::decode_graph_selftest_sources(manifest.bytes(), fixture);
  auto configuration = admit_selftest_configuration(
      admission.require_dependency(dependencies, sources.configuration, absent),
      execution);
  return {
      .configuration = std::move(configuration),
      .parameters = &admission.require_dependency(dependencies,
                                                  sources.parameters, absent),
      .input =
          &admission.require_dependency(dependencies, sources.input, absent),
      .target =
          &admission.require_dependency(dependencies, sources.target, absent),
  };
}

} // namespace kamerton::runner
