#include "kamerton/artifacts/selftest_fixture.hpp"

#include "kamerton/artifacts/error.hpp"
#include "kamerton/contracts/protocol/common_selftest_input.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"
#include "kamerton/contracts/protocol/optimizer_selftest_input.hpp"

namespace kamerton::artifacts {

std::vector<SelftestFixture> load_selftest_fixtures(
    const SelftestCatalog &catalog,
    const contracts::protocol::detail::JsonValue::Array &rows) {
  std::vector<SelftestFixture> fixtures;
  fixtures.reserve(rows.size());
  for (const auto &row : rows) {
    fixtures.push_back(load_selftest_fixture(catalog, row));
  }
  return fixtures;
}

namespace {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;

const std::string &text(const wire::JsonObject &record, std::string_view name) {
  return wire::require_string(wire::required(record, name, "selftest fixture"),
                              name);
}

void common_dependencies(const SelftestCatalog &catalog,
                         SelftestFixture &fixture) {
  const auto decoded = protocol::decode_common_selftest_input(
      fixture.input.bytes(), fixture.input.reference());
  if (const auto *initialization =
          std::get_if<protocol::InitializationInputs>(&decoded)) {
    for (const auto &source : {
             initialization->configuration,
             initialization->initialization_input,
         }) {
      fixture.dependencies.push_back(catalog.load(source));
    }
  }
}

void graph_dependencies(const SelftestCatalog &catalog,
                        SelftestFixture &fixture) {
  const auto decoded = protocol::decode_graph_selftest_template(
      fixture.input.bytes(), fixture.input.reference());
  auto manifest = catalog.load(decoded.case_manifest);
  const auto sources =
      protocol::decode_graph_selftest_sources(manifest.bytes(), decoded);
  for (const auto &source : {
           sources.configuration,
           sources.parameters,
           sources.input,
           sources.target,
       }) {
    fixture.dependencies.push_back(catalog.load_member(source, manifest));
  }
  fixture.dependencies.push_back(std::move(manifest));
}

void optimizer_dependencies(const SelftestCatalog &catalog,
                            SelftestFixture &fixture) {
  const auto decoded = protocol::decode_optimizer_selftest_template(
      fixture.input.bytes(), fixture.input.reference());
  for (std::size_t variant = 0U; variant < decoded.case_manifests.size();
       ++variant) {
    auto manifest = catalog.load(decoded.case_manifests[variant]);
    const auto sources = protocol::decode_optimizer_selftest_sources(
        manifest.bytes(), decoded, variant);
    for (const auto &source :
         {sources.configuration, sources.input, sources.target}) {
      fixture.dependencies.push_back(catalog.load_member(source, manifest));
    }
    for (const auto &apply : sources.applies) {
      for (const auto &source : {
               apply.parameters,
               apply.descriptor,
               apply.state_tensorpack,
               apply.ledger,
               apply.freeze_selection,
           }) {
        fixture.dependencies.push_back(catalog.load_member(source, manifest));
      }
    }
    fixture.dependencies.push_back(std::move(manifest));
  }
}
} // namespace

SelftestFixture load_selftest_fixture(const SelftestCatalog &catalog,
                                      const wire::JsonValue &value) {
  const auto &row = wire::require_object(value, "selftest row");
  SelftestFixture result{
      .input = catalog.load(
          catalog.object(text(row, "input_sha256"), text(row, "purpose"))),
      .dependencies = {},
      .exact_expected = {},
  };
  const auto &comparison = wire::require_object(
      wire::required(row, "comparison", "selftest row"), "comparison");
  if (text(comparison, "kind") == "exact_bytes") {
    const auto answer = catalog.load(
        catalog.object(text(comparison, "expected_sha256"), "expected"));
    result.exact_expected.assign(answer.bytes().begin(), answer.bytes().end());
    common_dependencies(catalog, result);
  } else if (text(comparison, "kind") == "numerical" &&
             text(row, "purpose") == "graph_case1a_forward_backward") {
    graph_dependencies(catalog, result);
  } else if (text(comparison, "kind") == "numerical" &&
             text(row, "purpose") == "optimizer_apply_kat") {
    optimizer_dependencies(catalog, result);
  } else {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "retained selftest row has no declared input closure");
  }
  return result;
}

} // namespace kamerton::artifacts
