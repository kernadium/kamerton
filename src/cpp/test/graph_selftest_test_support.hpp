#pragma once

#include "doctest/doctest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "common_selftest_test_support.hpp"
#include "kamerton/artifacts/selftest_result.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::graph_selftest_test_support {
namespace support = common_selftest_test_support;
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;

struct Fixture final {
  artifacts::ArtifactPayload input;
  std::vector<artifacts::ArtifactPayload> dependencies;
  tensorpack::TensorPack expected_forward;
  tensorpack::TensorPack expected_backward;
  tensorpack::TensorPack expected_gradients;
};

/** Synthetic representation control only: these are retained answer bytes,
 * never an engine observation or an independent numerical evidence vote. */
inline artifacts::SelftestGraphObservation
expected_observation(const Fixture &fixture) {
  artifacts::SelftestGraphObservation observation;
  for (const auto &record : fixture.expected_forward.records()) {
    auto name = record.name();
    if (name == "prediction") {
      name = "output";
    } else {
      constexpr std::string_view suffix = ".next_residual_stream";
      REQUIRE(name.ends_with(suffix));
      name.replace(name.size() - suffix.size(), suffix.size(),
                   ".residual_stream");
    }
    observation.activation_cache.emplace_back(
        name, record.element_data_type(),
        std::vector<std::uint64_t>(record.shape().begin(),
                                   record.shape().end()),
        std::vector<std::byte>(record.payload().begin(),
                               record.payload().end()));
  }
  for (const auto &record : fixture.expected_backward.records()) {
    if (record.name() == "loss" || record.name() == "input_gradient") {
      observation.backward.push_back(record);
    }
  }
  REQUIRE(observation.backward.size() == 2U);
  observation.gradients = tensorpack::write_tensor_pack(
      fixture.expected_gradients.records(),
      tensorpack::record_resource_budget(fixture.expected_gradients.records()));
  return observation;
}

inline tensorpack::TensorPack
expected_pack(const wire::JsonValue::Array &artifacts,
              const std::filesystem::path &goldens, std::string_view role) {
  for (const auto &value : artifacts) {
    const auto &record = wire::require_object(value, "expected fixture record");
    if (support::text(record, "role") == role) {
      protocol::ArtifactReference reference(
          std::string(role), support::text(record, "contract_id"),
          support::text(record, "media_type"), support::text(record, "path"),
          support::text(record, "byte_count"), support::text(record, "sha256"));
      const auto payload = support::read_payload(goldens, reference);
      return tensorpack::read_tensor_pack(
          payload.bytes(), reference.sha256(),
          {payload.bytes().size(), 64U, payload.bytes().size()});
    }
  }
  throw std::runtime_error("selected graph answer object is absent");
}

/** One retained graph fixture with its forward, backward and gradient
 * answers from the case manifest. */
inline Fixture
fixture_with_answers(const artifacts::SelftestCatalog &catalog,
                     const std::filesystem::path &goldens,
                     const protocol::GraphSelftestTemplate &decoded,
                     artifacts::SelftestFixture fixture) {
  const auto manifest = catalog.load(decoded.case_manifest);
  const auto manifest_document = wire::parse_protocol_json(manifest.bytes());
  const auto &manifest_object =
      wire::require_object(manifest_document, "case manifest");
  const auto &answers = wire::require_array(
      wire::required(manifest_object, "artifacts", "case manifest"), "answers");
  return {
      std::move(fixture.input), std::move(fixture.dependencies),
      expected_pack(answers, goldens, "phase01_expected_forward"),
      expected_pack(answers, goldens, "phase01_expected_backward"),
      expected_pack(answers, goldens, "phase01_expected_gradient_snapshot")};
}

inline std::vector<Fixture>
retained_fixtures(const std::filesystem::path &repository) {
  return support::route_template_fixtures<Fixture>(
      repository, "graph_case1a_forward_backward",
      protocol::decode_graph_selftest_template, fixture_with_answers);
}

[[nodiscard]] inline tensorpack::TensorPack
read_tensor_pack(std::span<const std::byte> bytes) {
  return tensorpack::read_tensor_pack(bytes, cryptography::sha256_hex(bytes),
                                      {bytes.size(), 128U, bytes.size()});
}

inline void
check_tensor_inventory(std::span<const tensorpack::TensorRecord> observed,
                       const tensorpack::TensorPack &expected,
                       bool check_payload_size = false) {
  REQUIRE(observed.size() == expected.records().size());
  for (const auto &record : observed) {
    const auto *answer = expected.find(record.name());
    REQUIRE(answer != nullptr);
    CHECK(std::ranges::equal(record.shape(), answer->shape()));
    CHECK(contracts::identifier(record.element_data_type()) ==
          contracts::identifier(answer->element_data_type()));
    if (check_payload_size) {
      CHECK(record.payload().size() == answer->payload().size());
    }
  }
}

inline void check_tensor_inventory(std::span<const std::byte> bytes,
                                   const tensorpack::TensorPack &expected,
                                   bool check_payload_size = false) {
  check_tensor_inventory(read_tensor_pack(bytes).records(), expected,
                         check_payload_size);
}

template <typename RouteRange, typename FixtureRange, typename ParseExecution,
          typename DecodeTemplate, typename Action>
inline void for_each_matching_fixture(const RouteRange &routes,
                                      const FixtureRange &fixtures,
                                      ParseExecution &&parse_execution,
                                      DecodeTemplate &&decode_template,
                                      Action &&action) {
  for (const auto &route : routes) {
    const auto execution = parse_execution(route);
    for (const auto &fixture : fixtures) {
      const auto decoded =
          decode_template(fixture.input.bytes(), fixture.input.reference());
      if (decoded.numeric_mode == execution.data_types().compute) {
        action(route, execution, fixture, decoded);
      }
    }
  }
}

template <typename Error, typename RouteRange, typename FixtureRange,
          typename ParseExecution, typename DecodeTemplate, typename Execute,
          typename DuplicateDependency>
inline void check_dependency_authority_refusals(
    const RouteRange &routes, const FixtureRange &fixtures,
    ParseExecution &&parse_execution, DecodeTemplate &&decode_template,
    Execute &&execute, DuplicateDependency &&duplicate_dependency) {
  REQUIRE_FALSE(routes.empty());
  for (const auto &route : routes) {
    const auto compute_dtype = parse_execution(route).data_types().compute;
    std::size_t route_matches = 0U;
    std::size_t route_wrong_mode = 0U;
    for (const auto &fixture : fixtures) {
      const auto decoded =
          decode_template(fixture.input.bytes(), fixture.input.reference());
      if (decoded.numeric_mode == compute_dtype) {
        ++route_matches;
        auto incomplete = fixture.dependencies;
        incomplete.pop_back();
        CHECK_THROWS_AS(static_cast<void>(execute(fixture.input.bytes(),
                                                  fixture.input.reference(),
                                                  incomplete, route)),
                        Error);
        incomplete = fixture.dependencies;
        duplicate_dependency(incomplete);
        CHECK_THROWS_AS(static_cast<void>(execute(fixture.input.bytes(),
                                                  fixture.input.reference(),
                                                  incomplete, route)),
                        Error);
      } else {
        ++route_wrong_mode;
        CHECK_THROWS_AS(static_cast<void>(execute(fixture.input.bytes(),
                                                  fixture.input.reference(),
                                                  fixture.dependencies, route)),
                        Error);
      }
    }
    CHECK(route_matches >= 1U);
    CHECK(route_wrong_mode >= 1U);
  }
}

template <typename FixturesRange, typename RouteRange, typename ParseExecution,
          typename DecodeTemplate, typename Execute, typename Verify>
inline void for_each_observed_fixture(const RouteRange &routes,
                                      const FixturesRange &fixtures,
                                      std::string_view required_backend_id,
                                      ParseExecution &&parse_execution,
                                      DecodeTemplate &&decode_template,
                                      Execute &&execute, Verify &&verify) {
  for_each_matching_fixture(
      routes, fixtures, parse_execution, decode_template,
      [&](const auto &route, const auto &execution, const auto &fixture,
          const auto &) {
        if (required_backend_id.empty() ||
            execution.target().backend_id == required_backend_id) {
          verify(execution, fixture,
                 execute(fixture.input.bytes(), fixture.input.reference(),
                         fixture.dependencies, route));
        }
      });
}

template <typename FixturesRange, typename RouteRange, typename ParseExecution,
          typename DecodeTemplate, typename Execute, typename Verify>
inline void for_each_replayed_fixture(const RouteRange &routes,
                                      const FixturesRange &fixtures,
                                      ParseExecution &&parse_execution,
                                      DecodeTemplate &&decode_template,
                                      Execute &&execute, Verify &&verify) {
  REQUIRE(fixtures.size() == 2U);
  for_each_matching_fixture(routes, fixtures, parse_execution, decode_template,
                            [&](const auto &route, const auto &execution,
                                const auto &fixture, const auto &) {
                              CAPTURE(execution.target().configuration_id);
                              const auto run = [&] {
                                return execute(fixture.input.bytes(),
                                               fixture.input.reference(),
                                               fixture.dependencies, route);
                              };
                              verify(execution, fixture, run(), run());
                            });
}

} // namespace kamerton::graph_selftest_test_support
