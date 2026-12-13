#include "kamerton/contracts/protocol/graph_selftest_input.hpp"

#include <utility>

#include "selftest_input_internal.hpp"

namespace kamerton::contracts::protocol {
namespace {
namespace wire = detail;
using selftest_input_internal::authenticated_json;
using selftest_input_internal::invalid;
using selftest_input_internal::role;
using selftest_input_internal::source;
using selftest_input_internal::text;
} // namespace

GraphSelftestTemplate
decode_graph_selftest_template(std::span<const std::byte> bytes,
                               const ArtifactReference &selected) {
  auto [numeric_mode, manifests] =
      selftest_input_internal::decode_selftest_template_manifests<1U>(
          bytes, selected, "graph_case1a_forward_backward");
  return {
      .numeric_mode = std::move(numeric_mode),
      .case_manifest = std::move(manifests[0U]),
  };
}

GraphSelftestSources
decode_graph_selftest_sources(std::span<const std::byte> bytes,
                              const GraphSelftestTemplate &selected) {
  const auto document = authenticated_json(bytes, selected.case_manifest);
  const auto &object = wire::require_object(document, role);
  selftest_input_internal::require_case_manifest_fields(object);
  if (text(object, "case_id") != "case1_benign_graph_v1" ||
      text(object, "variant_id") != "benign_mse_output_bias" ||
      text(object, "numeric_mode") != selected.numeric_mode) {
    invalid();
  }
  const auto &artifacts = selftest_input_internal::unique_artifacts(object);
  constexpr std::string_view tensor = "kamerton:tensorpack:1.0";
  constexpr std::string_view media = "application/vnd.kamerton.tensorpack.v1";
  return {
      .configuration = source(artifacts, "configuration",
                              "kamerton:configuration:1.0", "application/json"),
      .parameters = source(artifacts, "initial_parameters", tensor, media),
      .input = source(artifacts, "logical_input", tensor, media),
      .target = source(artifacts, "logical_target", tensor, media),
  };
}

} // namespace kamerton::contracts::protocol
