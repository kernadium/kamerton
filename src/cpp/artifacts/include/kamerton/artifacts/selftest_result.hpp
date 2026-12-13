#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <variant>

#include "kamerton/artifacts/selftest_fixture.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/tolerance_result.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::artifacts {

/** Private selftest custody/projection only: no engine execution, numerical
 * evaluator, tolerance selection, or public activation. */
enum class SelftestDisposition : std::uint8_t { passed, failed, no_evidence };

struct SelftestGraphObservation final {
  std::vector<tensorpack::TensorRecord> activation_cache;
  std::vector<tensorpack::TensorRecord> backward;
  std::vector<std::byte> gradients;
};

struct SelftestOptimizerObservation final {
  std::string optimizer_variant;
  std::uint64_t apply_index;
  std::vector<std::byte> parameters;
  std::vector<std::byte> state_tensorpack;
};

using SelftestObservation =
    std::variant<std::vector<std::byte>, SelftestGraphObservation,
                 std::vector<SelftestOptimizerObservation>>;

struct SelftestResult final {
  std::string fixture_id;
  SelftestDisposition disposition;
  SelftestObservation observation;
};

/** Engine-owned observation types, carried without runtime or execution state.
 * Sharing this custody DTO does not share either engine's evaluator. */
template <typename Graph, typename Optimizer>
using ProducerSelftestObservation =
    std::variant<std::vector<std::byte>, Graph, std::vector<Optimizer>>;

template <typename Graph, typename Optimizer>
struct ProducerSelftestResult final {
  std::string fixture_id;
  SelftestDisposition disposition = SelftestDisposition::no_evidence;
  ProducerSelftestObservation<Graph, Optimizer> observation;
};

/** Existing byte equality/outcome composition only. Typed graph/optimizer
 * completion is never calibrated accuracy evidence or aggregate PASS. */
template <typename Graph, typename Optimizer>
[[nodiscard]] ProducerSelftestResult<Graph, Optimizer>
compose_selftest_observation(
    std::string fixture_id,
    ProducerSelftestObservation<Graph, Optimizer> observation,
    std::span<const std::byte> exact_expected) {
  auto disposition = SelftestDisposition::no_evidence;
  if (const auto *bytes = std::get_if<std::vector<std::byte>>(&observation)) {
    disposition = std::ranges::equal(*bytes, exact_expected)
                      ? SelftestDisposition::passed
                      : SelftestDisposition::failed;
  }
  return {std::move(fixture_id), disposition, std::move(observation)};
}

/** Representation-only projection. The two producer adapters supply field
 * and byte projections, never numerical evaluation or backend execution. */
template <typename Graph, typename Optimizer, typename GraphProjection,
          typename OptimizerProjection>
[[nodiscard]] std::vector<SelftestResult> project_selftest_results(
    std::span<const ProducerSelftestResult<Graph, Optimizer>> results,
    GraphProjection project_graph, OptimizerProjection project_optimizer) {
  std::vector<SelftestResult> projected;
  for (const auto &result : results) {
    auto observation = std::visit(
        [&](const auto &actual) -> SelftestObservation {
          using Actual = std::remove_cvref_t<decltype(actual)>;
          if constexpr (std::is_same_v<Actual, std::vector<std::byte>>) {
            return actual;
          } else if constexpr (std::is_same_v<Actual, Graph>) {
            return project_graph(actual);
          } else {
            std::vector<SelftestOptimizerObservation> applies;
            applies.reserve(actual.size());
            for (const auto &apply : actual) {
              applies.push_back(project_optimizer(apply));
            }
            return applies;
          }
        },
        result.observation);
    projected.push_back(
        {result.fixture_id, result.disposition, std::move(observation)});
  }
  return projected;
}

template <typename Graph, typename Optimizer>
[[nodiscard]] std::vector<SelftestResult> selftest_result_statuses(
    std::span<const ProducerSelftestResult<Graph, Optimizer>> results) {
  std::vector<SelftestResult> statuses;
  for (const auto &result : results) {
    statuses.push_back(
        {result.fixture_id, result.disposition, std::vector<std::byte>{}});
  }
  return statuses;
}

struct SelftestIdentities final {
  std::string fixture_id;
  std::vector<contracts::protocol::ContentIdentity> expected;
  std::vector<contracts::protocol::ContentIdentity> observed;
};

struct SelftestComparisonRow final {
  std::string fixture_id;
  std::vector<contracts::protocol::ToleranceComparisonResult> results;
};

struct SelftestReport final {
  contracts::protocol::detail::JsonValue provenance;
  bool passed{};
};

/** Caller authenticates build-owned roster and admits its own engine route
 * before using these backend-free closed declaration helpers. */
[[nodiscard]] contracts::protocol::detail::JsonValue::Array
selected_selftest_rows(
    std::span<const std::byte> roster,
    const contracts::protocol::detail::JsonValue &selected_execution);

[[nodiscard]] std::vector<std::size_t> bind_selftest_fixtures(
    const contracts::protocol::detail::JsonValue::Array &selected_rows,
    std::span<const SelftestFixture> fixtures);

[[nodiscard]] bool selftest_results_passed(
    const contracts::protocol::detail::JsonValue::Array &selected_rows,
    std::span<const SelftestResult> results);

/** Output identities preserve existing native observation bits. Answers enter
 * only this post-execution projection, never an engine execution leaf. */
[[nodiscard]] std::vector<SelftestIdentities>
capture_selftest_identities(std::span<const std::byte> roster,
                            std::span<const SelftestFixture> fixtures,
                            std::span<const std::size_t> indices,
                            std::span<const SelftestResult> results,
                            const SelftestCatalog &catalog);

/** Producer-supplied comparison diagnostics only; NoEvidence remains nonPASS.
 * The engine adapter owns request/route admission and its outer report writer.
 */
[[nodiscard]] SelftestReport
compose_selftest_report(std::span<const std::byte> roster,
                        std::string_view roster_sha256,
                        std::span<const SelftestResult> observations,
                        std::span<const SelftestIdentities> identities,
                        std::span<const SelftestComparisonRow> comparisons);

} // namespace kamerton::artifacts
