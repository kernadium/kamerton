#include "kamerton/artifacts/selftest_result.hpp"

#include <algorithm>
#include <set>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/contracts/protocol/common_selftest_input.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"

namespace kamerton::artifacts {
namespace {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;
namespace codec = ::kamerton::tensorpack;

[[noreturn]] void invalid() {
  throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                      "private selftest output identities are incomplete");
}

const std::string &text(const wire::JsonObject &object, std::string_view name) {
  return wire::require_string(wire::required(object, name, "selftest identity"),
                              name);
}

protocol::ArtifactReference reference(const wire::JsonValue &value) {
  const auto &object = wire::require_object(value, "retained identity");
  return {text(object, "role"),       text(object, "contract_id"),
          text(object, "media_type"), text(object, "path"),
          text(object, "byte_count"), text(object, "sha256")};
}

void append(SelftestIdentities &identities,
            const artifacts::ArtifactPayload &expected,
            std::span<const std::byte> observed) {
  const auto &source = expected.reference();
  identities.expected.push_back(protocol::content_identity(source));
  identities.observed.push_back(protocol::content_identity(
      protocol::ArtifactReference{source.name(), source.contract_id(),
                                  source.media_type(), "private_observation",
                                  std::to_string(observed.size()),
                                  cryptography::sha256_hex(observed)}));
}

std::vector<codec::TensorRecord>
forward_comparison_records(const artifacts::ArtifactPayload &expected,
                           std::span<const codec::TensorRecord> cache) {
  const auto pack =
      codec::read_tensor_pack(expected.bytes(), expected.reference().sha256(),
                              codec::record_resource_budget(cache));
  std::set<std::string> names;
  std::size_t required_count = 0U;
  for (const auto &record : cache) {
    if (!names.insert(record.name()).second) {
      invalid();
    }
    if (record.name() == "output" ||
        record.name().ends_with(".residual_stream")) {
      ++required_count;
    }
  }
  if (required_count != pack.records().size()) {
    invalid();
  }
  std::vector<codec::TensorRecord> selected;
  for (const auto &record : pack.records()) {
    // Ordinary snapshot store names project to the existing retained phase
    // names, without modifying dtype, shape, payload or arithmetic.
    auto store = record.name();
    if (store == "prediction") {
      store = "output";
    } else if (store.ends_with(".next_residual_stream")) {
      store.replace(
          store.size() - std::string_view(".next_residual_stream").size(),
          std::string_view(".next_residual_stream").size(), ".residual_stream");
    } else {
      invalid();
    }
    const auto found = std::ranges::find_if(
        cache, [&](const auto &actual) { return actual.name() == store; });
    if (found == cache.end()) {
      invalid();
    }
    selected.emplace_back(record.name(), found->element_data_type(),
                          std::vector<std::uint64_t>(found->shape().begin(),
                                                     found->shape().end()),
                          std::vector<std::byte>(found->payload().begin(),
                                                 found->payload().end()));
  }
  return selected;
}

void graph_identities(SelftestIdentities &identities,
                      const artifacts::SelftestCatalog &catalog,
                      const SelftestFixture &fixture,
                      const wire::JsonObject &comparison,
                      const SelftestGraphObservation &observed) {
  const auto decoded = protocol::decode_graph_selftest_template(
      fixture.input.bytes(), fixture.input.reference());
  const auto manifest = catalog.load(decoded.case_manifest);
  const auto document = wire::parse_protocol_json(manifest.bytes());
  const auto &root = wire::require_object(document, "graph manifest");
  const auto &members = wire::require_array(
      wire::required(root, "artifacts", "graph manifest"), "members");
  std::set<std::string> phases;
  for (const auto &value : wire::require_array(
           wire::required(comparison, "comparisons", "graph row"), "sites")) {
    const auto &site = wire::require_object(value, "graph site");
    const auto &phase = text(site, "phase");
    if (!phases.insert(phase).second) {
      continue;
    }
    const auto &selected = wire::require_object(
        wire::required(site, "expected_pack_identity", "graph site"), "pack");
    const auto found = std::ranges::find_if(members, [&](const auto &member) {
      return text(wire::require_object(member, "member"), "sha256") ==
             text(selected, "sha256");
    });
    if (found == members.end()) {
      invalid();
    }
    const auto answer = catalog.load_member(reference(*found), manifest);
    auto records =
        phase == "canonical_forward_v1"
            ? forward_comparison_records(answer, observed.activation_cache)
            : observed.backward;
    if (phase == "canonical_backward_v1") {
      const auto gradients = codec::read_tensor_pack(
          observed.gradients, cryptography::sha256_hex(observed.gradients),
          {
              .maximum_file_bytes = observed.gradients.size(),
              .maximum_tensor_count = 128U,
              .maximum_total_payload_bytes = observed.gradients.size(),
          });
      records.insert(records.end(), gradients.records().begin(),
                     gradients.records().end());
    } else if (phase != "canonical_forward_v1") {
      invalid();
    }
    const auto bytes = codec::write_tensor_pack(
        records, codec::record_resource_budget(records));
    append(identities, answer, bytes);
  }
  if (identities.expected.size() != 2U) {
    invalid();
  }
}

void optimizer_identities(
    SelftestIdentities &identities, const artifacts::SelftestCatalog &catalog,
    const wire::JsonObject &comparison,
    std::span<const SelftestOptimizerObservation> observed) {
  std::size_t index = 0U;
  for (const auto &value : wire::require_array(
           wire::required(comparison, "variants", "optimizer row"),
           "variants")) {
    const auto &variant = wire::require_object(value, "variant");
    const auto manifest = catalog.load(
        reference(wire::required(variant, "source_case_manifest", "variant")));
    for (const auto &step_value : wire::require_array(
             wire::required(variant, "steps", "variant"), "applies")) {
      const auto &step = wire::require_object(step_value, "apply");
      if (index >= observed.size() ||
          observed[index].optimizer_variant !=
              text(variant, "optimizer_variant") ||
          std::to_string(observed[index].apply_index) !=
              text(step, "apply_index")) {
        invalid();
      }
      const auto &state = wire::require_object(
          wire::required(step, "expected_state", "apply"), "expected state");
      append(identities,
             catalog.load_member(reference(wire::required(state, "parameters",
                                                          "expected state")),
                                 manifest),
             observed[index].parameters);
      append(identities,
             catalog.load_member(
                 reference(wire::required(state, "optimizer_state_tensorpack",
                                          "expected state")),
                 manifest),
             observed[index].state_tensorpack);
      ++index;
    }
  }
  if (index != observed.size() || identities.expected.size() != 16U) {
    invalid();
  }
}
} // namespace

std::vector<SelftestIdentities>
capture_selftest_identities(std::span<const std::byte> roster,
                            std::span<const SelftestFixture> fixtures,
                            std::span<const std::size_t> indices,
                            std::span<const SelftestResult> results,
                            const SelftestCatalog &catalog) {
  if (results.size() != indices.size()) {
    invalid();
  }
  const auto document = wire::parse_protocol_json(roster);
  const auto &rows = wire::require_array(document, "private roster");
  std::vector<SelftestIdentities> identities;
  for (std::size_t index = 0U; index < results.size(); ++index) {
    if (indices[index] >= fixtures.size()) {
      invalid();
    }
    const auto &fixture = fixtures[indices[index]];
    const auto found = std::ranges::find_if(rows, [&](const auto &row) {
      return text(wire::require_object(row, "row"), "input_sha256") ==
                 fixture.input.reference().sha256() &&
             text(wire::require_object(row, "row"), "fixture_id") ==
                 results[index].fixture_id;
    });
    if (found == rows.end()) {
      invalid();
    }
    SelftestIdentities captured{
        .fixture_id = results[index].fixture_id,
        .expected = {},
        .observed = {},
    };
    const auto &comparison =
        wire::require_object(wire::required(wire::require_object(*found, "row"),
                                            "comparison", "row"),
                             "comparison");
    if (const auto *bytes =
            std::get_if<std::vector<std::byte>>(&results[index].observation)) {
      if (text(comparison, "kind") != "exact_bytes") {
        invalid();
      }
      const auto decoded = protocol::decode_common_selftest_input(
          fixture.input.bytes(), fixture.input.reference());
      captured.expected.push_back(protocol::common_selftest_output_identity(
          decoded, fixture.exact_expected));
      captured.observed.push_back(
          protocol::common_selftest_output_identity(decoded, *bytes));
    } else if (const auto *graph = std::get_if<SelftestGraphObservation>(
                   &results[index].observation)) {
      graph_identities(captured, catalog, fixture, comparison, *graph);
    } else {
      optimizer_identities(captured, catalog, comparison,
                           std::get<std::vector<SelftestOptimizerObservation>>(
                               results[index].observation));
    }
    identities.push_back(std::move(captured));
  }
  return identities;
}

} // namespace kamerton::artifacts
