#pragma once

#include "graph_selftest_test_support.hpp"
#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"

namespace kamerton::optimizer_selftest_test_support {
namespace support = common_selftest_test_support;
namespace wire = contracts::protocol::detail;
namespace protocol = contracts::protocol;

struct ExpectedApply final {
  tensorpack::TensorPack parameters;
  tensorpack::TensorPack state;
};
struct Fixture final {
  artifacts::ArtifactPayload input;
  std::vector<artifacts::ArtifactPayload> dependencies;
  std::vector<ExpectedApply> expected;
};

/** Checking-only copied answer representation, not engine execution or an
 * independent numerical evidence vote. Callers retain NoEvidence outcomes. */
inline std::vector<artifacts::SelftestOptimizerObservation>
expected_observations(const Fixture &fixture) {
  // Retained optimizer template: two variants, four applies per variant.
  REQUIRE(fixture.expected.size() == 8U);
  std::vector<artifacts::SelftestOptimizerObservation> values;
  for (std::size_t index = 0U; index < fixture.expected.size(); ++index) {
    const auto &expected = fixture.expected[index];
    values.push_back({
        .optimizer_variant =
            index < 4U ? "adamw32" : "hybrid_blockwise_adamw8bit",
        .apply_index = index % 4U + 1U,
        .parameters = tensorpack::write_tensor_pack(
            expected.parameters.records(),
            tensorpack::record_resource_budget(expected.parameters.records())),
        .state_tensorpack = tensorpack::write_tensor_pack(
            expected.state.records(),
            tensorpack::record_resource_budget(expected.state.records())),
    });
  }
  return values;
}

/** One retained optimizer fixture with the expected parameters and state of
 * every apply in both variants' case manifests. */
inline Fixture
fixture_with_answers(const artifacts::SelftestCatalog &catalog,
                     const std::filesystem::path &goldens,
                     const protocol::OptimizerSelftestTemplate &decoded,
                     artifacts::SelftestFixture fixture) {
  std::vector<ExpectedApply> expected;
  for (std::size_t variant = 0U; variant < 2U; ++variant) {
    const auto manifest = catalog.load(decoded.case_manifests[variant]);
    const auto sources = protocol::decode_optimizer_selftest_sources(
        manifest.bytes(), decoded, variant);
    const auto manifest_document = wire::parse_protocol_json(manifest.bytes());
    const auto &answers = wire::require_array(
        wire::required(wire::require_object(manifest_document, "manifest"),
                       "artifacts", "manifest"),
        "answers");
    for (std::size_t index = 0U; index < sources.applies.size(); ++index) {
      const auto prefix = "apply0" + std::to_string(index + 1U) + "_";
      expected.push_back(
          {graph_selftest_test_support::expected_pack(
               answers, goldens, prefix + "next_parameters"),
           graph_selftest_test_support::expected_pack(
               answers, goldens, prefix + "next_optimizer_state_tensorpack")});
    }
  }
  return {std::move(fixture.input), std::move(fixture.dependencies),
          std::move(expected)};
}

inline std::vector<Fixture>
retained_fixtures(const std::filesystem::path &repository) {
  return support::route_template_fixtures<Fixture>(
      repository, "optimizer_apply_kat",
      protocol::decode_optimizer_selftest_template, fixture_with_answers);
}

inline void check_optimizer_observation_slot(
    std::size_t index, std::string_view variant, std::size_t apply_index,
    std::size_t update_count, std::span<const std::byte> parameters,
    std::span<const std::byte> state_tensorpack, const ExpectedApply &expected,
    bool check_variant_and_apply = true) {
  if (check_variant_and_apply) {
    CHECK(variant == (index < 4U ? "adamw32" : "hybrid_blockwise_adamw8bit"));
    CHECK(apply_index == index % 4U + 1U);
  }
  CHECK(update_count == index % 4U + 1U);
  graph_selftest_test_support::check_tensor_inventory(parameters,
                                                      expected.parameters);
  graph_selftest_test_support::check_tensor_inventory(state_tensorpack,
                                                      expected.state);
}
} // namespace kamerton::optimizer_selftest_test_support
