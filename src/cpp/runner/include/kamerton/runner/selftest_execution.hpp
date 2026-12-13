#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/optimizer_state_descriptor.hpp"
#include "kamerton/contracts/protocol/common_selftest_input.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"
#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/selftest.hpp"

namespace kamerton::runner {

/** A retained selftest configuration bound to the selected execution by
 * contracts; a source without its execution member is an invalid artifact.
 * The family passes the admitted value to the engine's functions; only
 * execute_optimizer_selftest below reads it, for its optimizer variant. */
[[nodiscard]] configuration::AdmittedConfiguration admit_selftest_configuration(
    const artifacts::ArtifactPayload &source,
    const contracts::protocol::detail::JsonValue &execution);

/** The engine-owned leaves of the common private selftest rows: the engine's
 * own state from an admitted initialization fixture, and the value
 * primitives the engine executes. */
struct CommonSelftestLeaves final {
  std::vector<std::byte> (*initialized_state)(
      const configuration::AdmittedConfiguration &configuration,
      const artifacts::ArtifactPayload &seed);
  std::vector<std::uint32_t> (*bfloat16_words)(
      std::span<const std::uint64_t> source);
  std::vector<std::uint32_t> (*binary32_words)(
      std::span<const std::uint64_t> source);
  std::vector<std::uint32_t> (*normal_words)(
      std::span<const std::array<std::uint32_t, 2U>> word_pairs);
  std::vector<std::uint32_t> (*permutation_words)(
      std::span<const std::array<std::uint32_t, 6U>> counter_key_words);
};

/** The initialized_state leaf, bound from the functions the engine plugs in:
 * the parser of its initialization input, its own initialization and its
 * own whole-engine state dump. The family calls them in that order and copies
 * the dumped bytes; it computes nothing. */
template <typename Engine, typename StateDump, auto ParseSeed, auto Initialize,
          StateDump (*DumpState)(const Engine &)>
[[nodiscard]] std::vector<std::byte>
initialized_state(const configuration::AdmittedConfiguration &configuration,
                  const artifacts::ArtifactPayload &seed_source) {
  const auto seed = ParseSeed(seed_source.bytes(), seed_source.bytes().size(),
                              seed_source.reference().sha256());
  const auto owner = Initialize(configuration, seed);
  const auto dump = DumpState(owner);
  return {dump.bytes().begin(), dump.bytes().end()};
}

/** A word-rounding leaf, bound from the scalar rounding function the engine
 * executes and the rounding route that function selects by its tag type. */
template <typename Route, std::vector<std::uint32_t> (*RoundWords)(
                              std::span<const std::uint64_t>, Route)>
[[nodiscard]] std::vector<std::uint32_t>
rounded_words(std::span<const std::uint64_t> source) {
  return RoundWords(source, Route{});
}

/** One common private selftest row: decode it, admit the selected execution
 * through the engine, then run its initialization or value fixture through
 * the engine's leaves. Expected payloads never enter this function. */
[[nodiscard]] std::vector<std::byte> execute_common_selftest(
    std::span<const std::byte> fixture_bytes,
    const contracts::protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::detail::JsonValue &execution,
    const SelftestAdmission &admission, const CommonSelftestLeaves &leaves);

/** Engine-owned private common selftest executor signature. Expected payloads
 * never enter; no public selftest result or artifact schema is selected. */
using CommonSelftestExecutor = std::vector<std::byte>(
    std::span<const std::byte>, const contracts::protocol::ArtifactReference &,
    std::span<const artifacts::ArtifactPayload>,
    const contracts::protocol::detail::JsonValue &);

/** Assemble a CommonSelftestLeaves table pairing one engine's initialization
 * leaf with the shared C++ scalar-rounding and Philox value-row leaves. */
[[nodiscard]] CommonSelftestLeaves
    shared_value_common_selftest_leaves(std::vector<std::byte> (
        *initialized_state_leaf)(const configuration::AdmittedConfiguration &,
                                 const artifacts::ArtifactPayload &)) noexcept;

/** Execute one common private selftest row by binding the engine's own
 * initialization and state-dump functions alongside the shared C++ value-row
 * leaves. */
template <typename Engine, typename StateDump, auto Initialize,
          StateDump (*DumpState)(const Engine &)>
[[nodiscard]] std::vector<std::byte> execute_engine_common_selftest(
    std::span<const std::byte> fixture_bytes,
    const contracts::protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::detail::JsonValue &execution,
    const SelftestAdmission &admission) {
  const CommonSelftestLeaves leaves = shared_value_common_selftest_leaves(
      initialized_state<Engine, StateDump,
                        configuration::parse_initialization_input, Initialize,
                        DumpState>);
  return execute_common_selftest(fixture_bytes, selected, dependencies,
                                 execution, admission, leaves);
}

/** Reloaded engine owner and authenticated descriptor payload/identity for one
 * optimizer selftest apply step. */
template <typename Owner, typename PayloadId>
struct ReloadedOptimizerSelftestOwner final {
  Owner owner;
  const artifacts::ArtifactPayload *descriptor = nullptr;
  PayloadId descriptor_identity;
};

/** Bind the parameter and descriptor sources for one optimizer selftest apply,
 * decode the descriptor, load parameters, construct the exact source-generation
 * authority from the engine's trailing identity arguments, and join state. */
template <typename PayloadId, typename GenerationId, typename StateArtifact,
          typename DecodeDescriptor, typename LoadParameters,
          typename LoadState, typename TailAuthorityArgs>
[[nodiscard]] auto reload_optimizer_selftest_owner(
    const configuration::AdmittedConfiguration &configuration,
    const contracts::protocol::OptimizerApplyInputs &apply,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const SelftestAdmission &admission,
    const DecodeDescriptor &decode_descriptor,
    const LoadParameters &load_parameters, const LoadState &load_state,
    const TailAuthorityArgs &tail_authority_args) {
  constexpr std::string_view absent =
      "selected optimizer fixture source is absent";
  const auto &parameters =
      admission.require_dependency(dependencies, apply.parameters, absent);
  const auto &descriptor =
      admission.require_dependency(dependencies, apply.descriptor, absent);
  PayloadId descriptor_identity(descriptor.bytes().size(),
                                descriptor.reference().sha256());
  const auto source_descriptor =
      decode_descriptor(descriptor.bytes(), descriptor_identity);
  auto owner = load_parameters(configuration, parameters.bytes(),
                               parameters.reference().sha256());
  const auto authority = std::make_from_tuple<StateArtifact>(std::tuple_cat(
      std::forward_as_tuple(
          parameters.bytes().size(), parameters.reference().sha256(),
          GenerationId(source_descriptor.parameter_generation_id)),
      tail_authority_args(owner)));
  load_state(owner, parameters.bytes(), authority);
  using Owner = decltype(owner);
  return ReloadedOptimizerSelftestOwner<Owner, PayloadId>{
      .owner = std::move(owner),
      .descriptor = &descriptor,
      .descriptor_identity = std::move(descriptor_identity),
  };
}

/** Admitted graph selftest configuration and borrowed source payloads bound
 * from the selected fixture template and its five dependencies. */
struct AdmittedGraphSelftest final {
  configuration::AdmittedConfiguration configuration;
  const artifacts::ArtifactPayload *parameters = nullptr;
  const artifacts::ArtifactPayload *input = nullptr;
  const artifacts::ArtifactPayload *target = nullptr;
};

/** Decode a graph private selftest template, verify its selected execution
 * mode and five dependencies, and bind its configuration, parameters, input,
 * and target payloads. Expected payloads never enter this function. */
[[nodiscard]] AdmittedGraphSelftest
admit_graph_selftest(std::span<const std::byte> fixture_bytes,
                     const contracts::protocol::ArtifactReference &selected,
                     std::span<const artifacts::ArtifactPayload> dependencies,
                     const contracts::protocol::detail::JsonValue &execution,
                     const SelftestAdmission &admission);

/** The optimizer private selftest row: decode it, admit the selected
 * execution through the engine, bind both variants' sources and
 * configurations, then run every retained apply in order through the
 * engine's own apply. Expected payloads never enter this function. */
template <typename Observation,
          Observation (*Apply)(
              const configuration::AdmittedConfiguration &,
              const contracts::protocol::OptimizerSelftestSources &,
              const contracts::protocol::OptimizerApplyInputs &,
              std::span<const artifacts::ArtifactPayload>, std::uint64_t)>
[[nodiscard]] std::vector<Observation> execute_optimizer_selftest(
    std::span<const std::byte> fixture_bytes,
    const contracts::protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::detail::JsonValue &execution,
    const SelftestAdmission &admission) {
  const auto fixture = contracts::protocol::decode_optimizer_selftest_template(
      fixture_bytes, selected);
  admission.require_execution(execution);
  const auto route =
      contracts::protocol::detail::parse_requested_execution(execution);
  if (route.data_types().compute != fixture.numeric_mode ||
      route.data_types().storage != fixture.numeric_mode) {
    throw RunnerError(RunnerErrorCode::invalid_execution,
                      "optimizer fixture mode differs from selected execution");
  }
  // Contract: the retained fixture's two case manifests and 46 sources.
  if (dependencies.size() != 48U) {
    throw RunnerError(
        RunnerErrorCode::invalid_artifact,
        "optimizer fixture requires two manifests and 46 sources");
  }
  const auto selected_sources =
      admitted_optimizer_sources(fixture, dependencies, admission);
  std::vector<Observation> observations;
  for (const auto &sources : selected_sources) {
    const auto configuration = admit_selftest_configuration(
        admission.require_dependency(
            dependencies, sources.configuration,
            "selected optimizer fixture source is absent"),
        execution);
    if (!configuration.optimizer_configuration().has_value() ||
        configuration::identifier(
            configuration.optimizer_configuration()->optimizer_variant()) !=
            sources.optimizer_variant) {
      throw RunnerError(RunnerErrorCode::invalid_artifact,
                        "optimizer source configuration variant differs");
    }
    for (std::size_t index = 0U; index < sources.applies.size(); ++index) {
      observations.push_back(Apply(configuration, sources,
                                   sources.applies[index], dependencies,
                                   index + 1U));
    }
  }
  return observations;
}

} // namespace kamerton::runner
