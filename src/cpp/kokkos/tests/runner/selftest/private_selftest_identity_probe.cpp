#include <iostream>

#include "../../../../test/protocol_json_test_support.hpp"
#include "../../../../test/test_assertion_support.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"
#include "private_selftest_test_support.hpp"

namespace detail = kamerton::kokkos::runner::detail;
namespace wire = kamerton::contracts::protocol::detail;
namespace artifacts = kamerton::artifacts;
namespace codec = kamerton::tensorpack;

namespace {
void require(bool condition) {
  kamerton::test::expect(condition,
                         "retained actual-output identity control failed");
}

std::vector<std::byte> read(const std::filesystem::path &directory,
                            const std::string &name) {
  return artifacts::read_bounded_file(directory / name, 8U * 1024U * 1024U);
}

std::vector<codec::TensorRecord> records(const std::vector<std::byte> &bytes) {
  const auto pack =
      codec::read_tensor_pack(bytes, kamerton::cryptography::sha256_hex(bytes),
                              {bytes.size(), 128U, bytes.size()});
  return {pack.records().begin(), pack.records().end()};
}

std::vector<detail::PrivateSelftestResult>
replay(const std::filesystem::path &directory,
       const kamerton::kokkos::runner::test_support::PrivateSelftestInputs
           &inputs) {
  std::vector<detail::PrivateSelftestResult> results;
  for (const auto &entry :
       kamerton::kokkos::runner::test_support::active_roster_rows(inputs)) {
    detail::PrivateSelftestResult result{
        .fixture_id = entry.fixture_id,
        .disposition = artifacts::SelftestDisposition::no_evidence,
        .observation = std::vector<std::byte>{}};
    if (entry.exact_bytes) {
      result.observation = read(directory, entry.fixture_id + ".bytes");
      // The retained physical selector recorded these four exact rows PASS;
      // numerical rows retained their original NoEvidence dispositions.
      result.disposition = artifacts::SelftestDisposition::passed;
    } else if (entry.purpose == "graph_case1a_forward_backward") {
      result.observation = detail::GraphSelftestObservations{
          records(read(directory, "activation-cache.tp")),
          records(read(directory, "backward.tp")),
          read(directory, "gradients.tp")};
    } else {
      std::vector<detail::OptimizerApplyObservation> applies;
      for (const std::string variant :
           {"adamw32", "hybrid_blockwise_adamw8bit"}) {
        for (std::uint64_t index = 1U; index <= 4U; ++index) {
          const auto prefix = variant + "-" + std::to_string(index);
          auto descriptor = read(directory, prefix + "-descriptor.json");
          const kamerton::configuration::PayloadIdentity descriptor_identity{
              descriptor.size(),
              kamerton::cryptography::sha256_hex(descriptor)};
          applies.push_back(
              {variant,
               index,
               index,
               read(directory, prefix + "-parameters.tp"),
               {.descriptor_bytes = std::move(descriptor),
                .state_tensorpack_bytes = read(directory, prefix + "-state.tp"),
                .neuron_reset_generation_ledger_bytes =
                    read(directory, prefix + "-ledger.json"),
                .descriptor_identity = descriptor_identity}});
        }
      }
      result.observation = std::move(applies);
    }
    results.push_back(std::move(result));
  }
  return results;
}

template <typename Action> void require_refusal(const Action &action) {
  try {
    static_cast<void>(action());
  } catch (const kamerton::kokkos::runner::RunnerError &) {
    return;
  }
  throw std::runtime_error(
      "incomplete or ambiguous observed roles were admitted");
}

template <typename Capture>
void graph_negative_controls(
    std::vector<detail::PrivateSelftestResult> &results,
    const Capture &capture) {
  auto &cache =
      std::get<detail::GraphSelftestObservations>(results[1].observation)
          .activation_cache;
  const auto complete = cache;
  cache.push_back(cache.front());
  require_refusal(capture);
  cache = complete;
  std::erase_if(cache,
                [](const auto &record) { return record.name() == "output"; });
  require_refusal(capture);
  cache = complete;
  const auto &source = complete.front();
  cache.emplace_back(
      "blocks.99999999.residual_stream", source.element_data_type(),
      std::vector<std::uint64_t>(source.shape().begin(), source.shape().end()),
      std::vector<std::byte>(source.payload().begin(), source.payload().end()));
  require_refusal(capture);
  cache = complete;
}

artifacts::SelftestComparisonRow
projection_graph_verdicts(const wire::JsonObject &result) {
  const auto &evidence = wire::require_object(
      wire::required(result, "comparison_evidence", "row"), "evidence");
  const auto &declaration = wire::require_object(
      wire::required(evidence, "declared_comparison", "evidence"), "declared");
  artifacts::SelftestComparisonRow supplied{
      wire::require_string(wire::required(result, "fixture_id", "row"), "id"),
      {}};
  std::string previous;
  for (const auto &value : wire::require_array(
           wire::required(declaration, "comparisons", "declared"), "sites")) {
    const auto &site = wire::require_object(value, "site");
    const auto &phase =
        wire::require_string(wire::required(site, "phase", "site"), "phase");
    if (phase != previous) {
      supplied.results.emplace_back(
          kamerton::contracts::protocol::ToleranceComparisonVerdict{});
      previous = phase;
    }
    // Synthetic projection values only; not an evaluator or accuracy evidence.
    std::get<kamerton::contracts::protocol::ToleranceComparisonVerdict>(
        supplied.results.back())
        .comparisons.push_back(
            kamerton::test::synthetic_passing_diagnostic(wire::require_string(
                wire::required(site, "comparison_id", "site"), "id")));
  }
  return supplied;
}

void report_controls(
    const kamerton::kokkos::runner::test_support::PrivateSelftestInputs &inputs,
    const artifacts::SelftestCatalog &catalog,
    std::span<const detail::PrivateSelftestResult> observations) {
  auto request_json = wire::parse_protocol_json(std::as_bytes(std::span(std::string_view(
      R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"private_projection_control","verb":"selftest","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]})"))));
  kamerton::test::mutable_field(request_json, "requested_execution") =
      wire::parse_protocol_json(
          wire::canonicalize_protocol_json(inputs.execution));
  const auto request = kamerton::contracts::protocol::parse_request(
      wire::canonicalize_protocol_json(request_json));
  std::vector<artifacts::SelftestComparisonRow> supplied;
  for (const auto &observation : observations) {
    if (std::holds_alternative<std::vector<std::byte>>(
            observation.observation)) {
      continue;
    }
    const std::size_t count =
        std::holds_alternative<detail::GraphSelftestObservations>(
            observation.observation)
            ? 2U
            : 8U;
    artifacts::SelftestComparisonRow row{observation.fixture_id, {}};
    for (std::size_t index = 0U; index < count; ++index) {
      // Projection control only: this existing reason is supplied explicitly,
      // not inferred from engine execution or a claim that an evaluator ran.
      row.results.push_back(kamerton::contracts::protocol::ComparisonNoEvidence{
          "comparison_role_closure", {"projection_control_only"}});
    }
    supplied.push_back(std::move(row));
  }
  const auto compose = [&] {
    return detail::compose_private_selftest_report(
        request, {.inventory = inputs.inventory,
                  .roster = inputs.roster,
                  .execution = &inputs.execution,
                  .fixtures = inputs.fixtures,
                  .observations = observations,
                  .catalog = &catalog,
                  .comparisons = supplied});
  };
  const auto report = compose();
  require(report.exit_code() == 1U && report.outputs().empty());
  const auto report_json = wire::parse_protocol_json(report.report_bytes());
  const auto &root = wire::require_object(report_json, "report");
  const auto &provenance =
      kamerton::test::required_object(root, "provenance", "report");
  const auto &selftest =
      kamerton::test::required_object(provenance, "selftest", "provenance");
  require(wire::require_string(
              wire::required(selftest, "fixture_roster_sha256", "selftest"),
              "digest") ==
          detail::private_authenticated_selftest_roster_sha256({
              .inventory = inputs.inventory,
              .roster = inputs.roster,
          }));
  const auto &rows =
      kamerton::test::required_array(selftest, "results", "selftest");
  require(rows.size() == 6U);
  kamerton::common_selftest_test_support::check_selftest_row_verdicts(
      rows, std::span<const detail::PrivateSelftestResult>(observations), 6U);
  for (std::size_t index = 0U; index < rows.size(); ++index) {
    const auto &row = wire::require_object(rows[index], "row");
    const bool exact = std::holds_alternative<std::vector<std::byte>>(
        observations[index].observation);
    const auto &expected = wire::required(row, "expected_identity", "row");
    require(exact
                ? wire::require_object(expected, "identity").names.size() == 5U
                : !wire::require_array(expected, "identities").empty());
  }
  std::cout << "projection-only report="
            << std::string(
                   reinterpret_cast<const char *>(report.report_bytes().data()),
                   report.report_bytes().size())
            << '\n';
  std::swap(supplied[0], supplied[1]);
  require_refusal(compose);
  std::swap(supplied[0], supplied[1]);
  const auto graph = std::ranges::find_if(rows, [](const auto &value) {
    const auto &row = wire::require_object(value, "row");
    return wire::require_string(wire::required(row, "fixture_id", "row"), "id")
        .starts_with("graph_");
  });
  require(graph != rows.end());
  supplied.front() =
      projection_graph_verdicts(wire::require_object(*graph, "row"));
  const auto still_failed = compose();
  require(still_failed.exit_code() == 1U);
  const auto failed_document =
      wire::parse_protocol_json(still_failed.report_bytes());
  const auto &failed_provenance = wire::require_object(
      wire::required(wire::require_object(failed_document, "report"),
                     "provenance", "report"),
      "provenance");
  const auto &failed_selftest = wire::require_object(
      wire::required(failed_provenance, "selftest", "provenance"), "selftest");
  const auto &failed_rows = wire::require_array(
      wire::required(failed_selftest, "results", "selftest"), "rows");
  const auto graph_index = static_cast<std::size_t>(graph - rows.begin());
  require(
      wire::require_string(
          wire::required(wire::require_object(failed_rows[graph_index], "row"),
                         "verdict", "row"),
          "verdict") == "failed");
  auto &diagnostics =
      std::get<kamerton::contracts::protocol::ToleranceComparisonVerdict>(
          supplied.front().results.front())
          .comparisons;
  const auto complete = diagnostics;
  diagnostics.pop_back();
  require_refusal(compose);
  diagnostics = complete;
  diagnostics.push_back(diagnostics.front());
  require_refusal(compose);
  diagnostics = complete;
  std::swap(diagnostics.front(), diagnostics.back());
  require_refusal(compose);
  diagnostics = complete;
  supplied.front().results.pop_back();
  require_refusal(compose);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2);
    const auto inputs =
        kamerton::kokkos::runner::test_support::private_selftest_inputs();
    const auto catalog = artifacts::SelftestCatalog{
        "tests/conformance/selftest-fixtures",
        kamerton::common_selftest_test_support::golden_directory(
            ".", inputs.inventory),
        inputs.inventory,
        artifacts::selftest_inventory_reference(inputs.inventory)};
    auto results = replay(argv[1], inputs);
    const auto capture = [&] {
      return detail::private_selftest_callbacks()
          .driver(inputs.inventory, inputs.roster, inputs.execution)
          .capture(inputs.fixtures, results, catalog);
    };
    const auto identities = capture();
    require(identities.size() == 6U);
    std::size_t count = 0U;
    std::vector<std::string> common_names;
    for (const auto &row : identities) {
      require(row.expected.size() == row.observed.size());
      require(row.expected.size() == 1U || row.expected.size() == 2U ||
              row.expected.size() == 16U);
      for (std::size_t index = 0U; index < row.expected.size(); ++index) {
        const auto &expected = row.expected[index];
        const auto &observed = row.observed[index];
        require(expected.name == observed.name &&
                expected.contract_id == observed.contract_id &&
                expected.media_type == observed.media_type &&
                expected.byte_count == observed.byte_count);
        require(kamerton::contracts::protocol::parse_content_identity(
                    kamerton::contracts::protocol::content_identity_json(
                        observed)) == observed);
        std::cout << row.fixture_id << ' ' << expected.name
                  << " expected=" << expected.sha256
                  << " observed=" << observed.sha256 << '\n';
        ++count;
      }
      if (row.expected.size() == 1U) {
        common_names.push_back(row.expected.front().name);
      }
    }
    require(count == 22U);
    require(common_names == std::vector<std::string>{
                                "scalar_conversion", "initial_parameters",
                                "normal_random_numbers", "random_permutation"});
    report_controls(inputs, catalog, results);
    std::get<std::vector<std::byte>>(results.front().observation).front() ^=
        std::byte{1U};
    const auto changed = capture();
    require(changed.front().expected == identities.front().expected);
    require(changed.front().observed.front().sha256 !=
            identities.front().observed.front().sha256);
    graph_negative_controls(results, capture);
    std::swap(results[0], results[1]);
    require_refusal(capture);
    results.pop_back();
    require_refusal(capture);
    std::cout << "host actual-byte identity controls passed; no numerical "
                 "verdict computed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
