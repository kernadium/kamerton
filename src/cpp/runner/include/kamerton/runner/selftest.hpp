#pragma once

#include <functional>
#include <optional>
#include <type_traits>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/selftest_result.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::runner {

/** Throw the family invalid-artifact runner error on selftest refusal. */
[[noreturn]] void invalid_selftest_artifact(std::string_view reason);

/** Validate the closed private-selftest request envelope and return the
 * canonical failure descriptor when any applicable selftest row failed. */
[[nodiscard]] std::optional<ProtocolFailureFields>
validate_completed_private_selftest(
    const contracts::protocol::RunnerRequest &request,
    const contracts::protocol::detail::JsonValue &selftest, bool passed);

/** Engine-owned admission/error leaves; the family driver has no engine import.
 */
struct SelftestAdmission final {
  std::string (*authenticate)(const artifacts::SelftestRosterInputs &);
  void (*require_execution)(const contracts::protocol::detail::JsonValue &);
  void (*invalid_artifact)(std::string_view);

  /** Match the complete authenticated reference; the caller supplies its
   * existing role-specific refusal wording and owner error adapter. */
  [[nodiscard]] const artifacts::ArtifactPayload &
  require_dependency(std::span<const artifacts::ArtifactPayload> dependencies,
                     const contracts::protocol::ArtifactReference &reference,
                     std::string_view missing_reason) const;

  /** Raise the engine's own invalid-artifact error; the artifact error is
   * only the fallback when no engine leaf is installed. */
  [[noreturn]] void refuse(std::string_view reason) const;
};

/** Both optimizer selftest variants' sources, decoded from their case
 * manifests in variant order. Every manifest and every source a variant names
 * must be among `dependencies`; `admission` refuses a missing one. */
[[nodiscard]] std::vector<contracts::protocol::OptimizerSelftestSources>
admitted_optimizer_sources(
    const contracts::protocol::OptimizerSelftestTemplate &fixture,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const SelftestAdmission &admission);

struct AdmittedSelftestRows final {
  contracts::protocol::detail::JsonValue::Array rows;
  std::vector<std::byte> roster;
  std::string roster_sha256;
};

[[nodiscard]] AdmittedSelftestRows
admit_selftest_rows(const artifacts::SelftestRosterInputs &declarations,
                    const contracts::protocol::detail::JsonValue &execution,
                    const SelftestAdmission &admission);

template <typename Observation>
using SelftestExecution = Observation (*)(
    std::span<const std::byte>, const contracts::protocol::ArtifactReference &,
    std::span<const artifacts::ArtifactPayload>,
    const contracts::protocol::detail::JsonValue &);

template <typename Graph, typename Optimizer> class SelftestDriver;

/** Everything one private selftest report is composed from: the build-owned
 * declarations, the selected execution, the loaded fixtures, the engine's
 * actual observations and the producer-supplied comparisons. The execution
 * and catalog are borrowed; a report missing either is refused. */
template <typename Graph, typename Optimizer>
struct SelftestReportInputs final {
  std::span<const std::byte> inventory;
  std::span<const std::byte> roster;
  const contracts::protocol::detail::JsonValue *execution = nullptr;
  std::span<const artifacts::SelftestFixture> fixtures;
  std::span<const artifacts::ProducerSelftestResult<Graph, Optimizer>>
      observations;
  const artifacts::SelftestCatalog *catalog = nullptr;
  std::span<const artifacts::SelftestComparisonRow> comparisons;
};

template <typename Graph, typename Optimizer> struct SelftestCallbacks final {
  SelftestAdmission admission;
  SelftestExecution<std::vector<std::byte>> common;
  SelftestExecution<Graph> graph;
  SelftestExecution<std::vector<Optimizer>> optimizer;
  std::vector<artifacts::SelftestResult> (*project)(
      std::span<const artifacts::ProducerSelftestResult<Graph, Optimizer>>);

  [[nodiscard]] SelftestDriver<Graph, Optimizer>
  driver(std::span<const std::byte> inventory,
         std::span<const std::byte> roster,
         const contracts::protocol::detail::JsonValue &execution) const;

  /** Settled protocol composition only, with no public dispatch activation
   * or invented missing-evidence reason; numerical evidence is
   * producer-supplied. The engine decides whether its own dispatch selected
   * selftest and publishes the protocol result through `complete`; this
   * sequence adds only the requested-execution match and its refusals. */
  template <typename Completion>
  [[nodiscard]] auto
  compose_selected_report(bool request_dispatched_to_selftest,
                          const contracts::protocol::RunnerRequest &request,
                          const SelftestReportInputs<Graph, Optimizer> &inputs,
                          const Completion &complete) const;
};

/** One engine's private-selftest callback table, assembled from the
 * engine-owned leaves given as template arguments (`InvalidArtifact` defaults
 * to the shared `invalid_selftest_artifact` refusal); it decides and computes
 * nothing. The table is a function-local static of the engine's own
 * instantiation, so host function addresses stay in that engine's entry point
 * and never reach a namespace-scope (device) initializer. */
template <typename Callbacks, auto Authenticate, auto RequireExecution,
          auto Common, auto Graph, auto Optimizer, auto Project,
          auto InvalidArtifact = invalid_selftest_artifact>
[[nodiscard]] const Callbacks &engine_selftest_callbacks() {
  static constexpr Callbacks callbacks{
      .admission =
          {
              .authenticate = Authenticate,
              .require_execution = RequireExecution,
              .invalid_artifact = InvalidArtifact,
          },
      .common = Common,
      .graph = Graph,
      .optimizer = Optimizer,
      .project = Project,
  };
  return callbacks;
}

/** Function signature for projecting engine-owned selftest observations. */
template <typename Graph, typename Optimizer>
using SelftestResultProjector = std::vector<artifacts::SelftestResult>(
    std::span<const artifacts::ProducerSelftestResult<Graph, Optimizer>>);

/** Convenience alias bundle specializing the shared driver, result, callback
 * table, and report inputs for one engine's observation types. */
template <typename Graph, typename Optimizer> struct EngineSelftestTypes final {
  using Driver = SelftestDriver<Graph, Optimizer>;
  using Result = Driver::Result;
  using Callbacks = Driver::Callbacks;
  using ReportInputs = SelftestReportInputs<Graph, Optimizer>;
  using Projector = SelftestResultProjector<Graph, Optimizer>;
};

/** Build one engine's private-selftest callback table, deducing the Graph and
 * Optimizer observation types from its execution callbacks. */
template <auto Authenticate, auto RequireExecution, auto Common, auto Graph,
          auto Optimizer, auto Project,
          auto InvalidArtifact = invalid_selftest_artifact>
[[nodiscard]] const auto &bound_selftest_callbacks() {
  using GraphObservation =
      std::invoke_result_t<decltype(Graph), std::span<const std::byte>,
                           const contracts::protocol::ArtifactReference &,
                           std::span<const artifacts::ArtifactPayload>,
                           const contracts::protocol::detail::JsonValue &>;
  using OptimizerObservations =
      std::invoke_result_t<decltype(Optimizer), std::span<const std::byte>,
                           const contracts::protocol::ArtifactReference &,
                           std::span<const artifacts::ArtifactPayload>,
                           const contracts::protocol::detail::JsonValue &>;
  using Callbacks =
      SelftestCallbacks<GraphObservation,
                        typename OptimizerObservations::value_type>;
  return engine_selftest_callbacks<Callbacks, Authenticate, RequireExecution,
                                   Common, Graph, Optimizer, Project,
                                   InvalidArtifact>();
}

/** Ordered private row driver only. Engines own admission, calls and
 * mathematics; CppArtifacts owns existing outcome/report composition. Numerical
 * observations remain NoEvidence, with no selected public protocol/tolerance
 * activation. */
template <typename Graph, typename Optimizer> class SelftestDriver final {
public:
  using Result = artifacts::ProducerSelftestResult<Graph, Optimizer>;
  using Callbacks = SelftestCallbacks<Graph, Optimizer>;

  SelftestDriver(const artifacts::SelftestRosterInputs &declarations,
                 const contracts::protocol::detail::JsonValue &execution,
                 Callbacks callbacks)
      : execution_(contracts::protocol::detail::clone_json_value(execution)),
        callbacks_(require_callbacks(callbacks)),
        admitted_(admit_selftest_rows(declarations, execution_,
                                      callbacks_.admission)) {}

  [[nodiscard]] std::vector<artifacts::SelftestFixture>
  load(const artifacts::SelftestCatalog &catalog) const {
    auto fixtures = artifacts::load_selftest_fixtures(catalog, admitted_.rows);
    static_cast<void>(bind(fixtures));
    return fixtures;
  }

  [[nodiscard]] std::vector<std::size_t>
  bind(std::span<const artifacts::SelftestFixture> fixtures) const {
    try {
      return artifacts::bind_selftest_fixtures(admitted_.rows, fixtures);
    } catch (const artifacts::ArtifactError &error) {
      fail(error.what());
    }
  }

  [[nodiscard]] std::vector<Result>
  execute(std::span<const artifacts::SelftestFixture> fixtures) const {
    const auto indices = bind(fixtures);
    std::vector<Result> results;
    results.reserve(admitted_.rows.size());
    for (std::size_t index = 0U; index < admitted_.rows.size(); ++index) {
      const auto &row = contracts::protocol::detail::require_object(
          admitted_.rows[index], "row");
      const auto &fixture = fixtures[indices[index]];
      results.push_back(
          artifacts::compose_selftest_observation<Graph, Optimizer>(
              text(row, "fixture_id"), observe(row, fixture),
              fixture.exact_expected));
    }
    return results;
  }

  [[nodiscard]] bool passed(std::span<const Result> results) const {
    const auto statuses = artifacts::selftest_result_statuses(results);
    return artifacts::selftest_results_passed(admitted_.rows, statuses);
  }

  [[nodiscard]] std::vector<artifacts::SelftestIdentities>
  capture(std::span<const artifacts::SelftestFixture> fixtures,
          std::span<const Result> results,
          const artifacts::SelftestCatalog &catalog) const {
    const auto indices = bind(fixtures);
    try {
      return artifacts::capture_selftest_identities(
          admitted_.roster, fixtures, indices, callbacks_.project(results),
          catalog);
    } catch (const artifacts::ArtifactError &error) {
      fail(error.what());
    }
  }

  /** Capture and compose one private report from the admitted declarations.
   * Engines retain request admission and final protocol-result publication. */
  [[nodiscard]] artifacts::SelftestReport compose_report(
      std::span<const artifacts::SelftestFixture> fixtures,
      std::span<const Result> results,
      const artifacts::SelftestCatalog &catalog,
      std::span<const artifacts::SelftestComparisonRow> comparisons) const {
    const auto identities = capture(fixtures, results, catalog);
    try {
      return artifacts::compose_selftest_report(
          admitted_.roster, admitted_.roster_sha256,
          callbacks_.project(results), identities, comparisons);
    } catch (const artifacts::ArtifactError &error) {
      fail(error.what());
    }
  }

private:
  using JsonValue = contracts::protocol::detail::JsonValue;
  using JsonObject = contracts::protocol::detail::JsonObject;

  static Callbacks require_callbacks(Callbacks callbacks) {
    if (callbacks.common == nullptr || callbacks.graph == nullptr ||
        callbacks.optimizer == nullptr || callbacks.project == nullptr ||
        callbacks.admission.invalid_artifact == nullptr) {
      throw artifacts::ArtifactError(
          artifacts::ArtifactErrorCode::invalid_artifact,
          "private selftest execution callback is missing");
    }
    return callbacks;
  }

  static const std::string &text(const JsonObject &object,
                                 std::string_view name) {
    namespace wire = contracts::protocol::detail;
    return wire::require_string(
        wire::required(object, name, "private selftest"), name);
  }

  [[noreturn]] void fail(std::string_view reason) const {
    callbacks_.admission.refuse(reason);
  }

  [[nodiscard]] artifacts::ProducerSelftestObservation<Graph, Optimizer>
  observe(const JsonObject &row,
          const artifacts::SelftestFixture &fixture) const {
    namespace wire = contracts::protocol::detail;
    const auto &comparison = wire::require_object(
        wire::required(row, "comparison", "private selftest"), "comparison");
    const auto &input = fixture.input;
    if (text(comparison, "kind") == "exact_bytes") {
      return callbacks_.common(input.bytes(), input.reference(),
                               fixture.dependencies, execution_);
    }
    const auto &route = wire::required(comparison, "admitted_route", "row");
    const auto &purpose = text(row, "purpose");
    if (purpose == "graph_case1a_forward_backward") {
      return callbacks_.graph(input.bytes(), input.reference(),
                              fixture.dependencies, route);
    }
    if (purpose == "optimizer_apply_kat") {
      return callbacks_.optimizer(input.bytes(), input.reference(),
                                  fixture.dependencies, route);
    }
    fail("private numerical row has no engine-owned execution");
  }

  JsonValue execution_;
  Callbacks callbacks_;
  // Copy only after admission; post-execution capture owns the authenticated
  // bytes rather than borrowing a caller buffer that may have expired.
  AdmittedSelftestRows admitted_;
};

template <typename Graph, typename Optimizer>
SelftestDriver<Graph, Optimizer> SelftestCallbacks<Graph, Optimizer>::driver(
    std::span<const std::byte> inventory, std::span<const std::byte> roster,
    const contracts::protocol::detail::JsonValue &execution) const {
  return {{.inventory = inventory, .roster = roster}, execution, *this};
}

template <typename Graph, typename Optimizer>
template <typename Completion>
auto SelftestCallbacks<Graph, Optimizer>::compose_selected_report(
    bool request_dispatched_to_selftest,
    const contracts::protocol::RunnerRequest &request,
    const SelftestReportInputs<Graph, Optimizer> &inputs,
    const Completion &complete) const {
  if (!request_dispatched_to_selftest || inputs.execution == nullptr ||
      request.requested_execution() !=
          contracts::protocol::detail::parse_requested_execution(
              *inputs.execution)) {
    admission.refuse("private selftest report lacks its selected request");
  }
  if (inputs.catalog == nullptr) {
    admission.refuse("private selftest report lacks its fixture catalog");
  }
  auto report = driver(inputs.inventory, inputs.roster, *inputs.execution)
                    .compose_report(inputs.fixtures, inputs.observations,
                                    *inputs.catalog, inputs.comparisons);
  try {
    return complete(request, std::move(report.provenance), report.passed);
  } catch (const artifacts::ArtifactError &error) {
    admission.refuse(error.what());
  }
}

} // namespace kamerton::runner
