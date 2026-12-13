#include "doctest/doctest.h"

#include "protocol_json_test_support.hpp"

#include <algorithm>
#include <string>

#include "kamerton/contracts/protocol/consumed_versions.hpp"

namespace {
namespace wire = kamerton::contracts::protocol::detail;

using kamerton::contracts::protocol::test_support::mutable_field;

TEST_CASE("Should accept exact consumed meanings when the three source-owned "
          "maps agree") {
  // Given: the independently named graph and q8-v2 meanings consumed by both
  // runners.
  auto declaration = wire::consumed_versions();
  const auto &spec =
      wire::require_object(mutable_field(declaration, "spec_versions"), "spec");
  const auto &formats = wire::require_object(
      mutable_field(declaration, "file_format_versions"), "formats");
  // When: the closed semantic maps are checked, without any local decision file
  // bytes.
  CHECK(wire::consumed_versions_match(declaration));
  // Then: numerical/state meaning and cache format identities remain explicit.
  CHECK(wire::require_string(wire::required(spec, "graph", "graph"), "graph") ==
        "residual_swiglu_mlp_v1");
  CHECK(wire::require_string(wire::required(formats, "optimizer_q8", "q8"),
                             "q8") == "dynamic_blockwise_q8_moment_tensors_v1");
  CHECK(
      wire::require_string(wire::required(formats, "activation_cache", "cache"),
                           "cache") == "activation_cache_v1");
}

TEST_CASE("Should refuse unknown missing and changed meanings when a "
          "checksummed declaration differs") {
  // Given: a lawful source declaration and each independently planted map
  // defect.
  for (const std::string_view field :
       {"spec_versions", "file_format_versions", "protocol_versions"}) {
    for (const unsigned defect : {0U, 1U, 2U, 3U}) {
      CAPTURE(field);
      CAPTURE(defect);
      auto declaration = wire::consumed_versions();
      auto &map =
          std::get<wire::JsonObject>(mutable_field(declaration, field).storage);
      // When: a meaning changes, disappears, is added, or an unused empty map
      // is claimed.
      if (defect == 0U) {
        map.values.front() = {.storage = std::string("unsupported_meaning")};
      } else if (defect == 1U) {
        map.names.pop_back();
        map.values.pop_back();
      } else if (defect == 2U) {
        map.names.emplace_back("unconsumed_meaning");
        map.values.push_back({.storage = std::string("1.0")});
      } else {
        map = {};
      }
      // Then: no extra/missing/foreign meaning is silently converted or
      // accepted.
      CHECK_FALSE(wire::consumed_versions_match(declaration));
    }
  }
}

TEST_CASE("Should refuse a missing or nonobject map when semantic metadata is "
          "malformed") {
  // Given: the exact declaration with one required map malformed or absent.
  auto declaration = wire::consumed_versions();
  mutable_field(declaration, "spec_versions") = {.storage = nullptr};
  // When: the production operation below consumes the stated input.
  // Then: no digest-only or dual-shape reader admits it.
  CHECK_THROWS(static_cast<void>(wire::consumed_versions_match(declaration)));
  declaration.names.clear();
  declaration.values.clear();
  CHECK_THROWS(static_cast<void>(wire::consumed_versions_match(declaration)));
}

TEST_CASE(
    "Should expose only the actually consumed subset when neutral meanings "
    "include another reader's format") {
  // Given: the shared neutral source owns suite and diagnostic formats too.
  auto declaration = wire::consumed_versions();
  // When: this native build's declared roster selects the public snapshot maps.
  const auto &formats = wire::require_object(
      mutable_field(declaration, "file_format_versions"), "formats");
  // Then: a suite manifest is not a C++ consumer, and the remaining format
  // count distinguishes HIP's diagnostic reader from Kokkos's smaller subset.
  CHECK(std::ranges::find(formats.names, std::string_view("suite_manifest")) ==
        formats.names.end());
  const bool diagnostic =
      std::ranges::find(formats.names,
                        std::string_view("diagnostic_capture")) !=
      formats.names.end();
  CHECK(formats.names.size() == (diagnostic ? 12U : 11U));
  CHECK(wire::require_string(
            wire::required(formats, "initialization_record", "formats"),
            "initialization record") == "kamerton:initialization:1.0");
  CHECK(wire::require_string(
            wire::required(formats, "neuron_reset_event", "formats"),
            "neuron reset event") == "kamerton.neuron-reset-event/v1");
}
TEST_CASE(
    "Should enforce consumer compatibility when known unused versions differ") {
  // Given: the exact used subset and a known neutral-core format unused by C++.
  auto declaration = wire::consumed_versions();
  auto &formats = std::get<wire::JsonObject>(
      mutable_field(declaration, "file_format_versions").storage);
  formats.names.emplace_back("suite_manifest");
  formats.values.push_back(
      {.storage = std::string("kamerton:suite_manifest:99.0")});
  // When: the production operation below consumes the stated input.
  // Then: a known unused version change passes without rewriting
  // provenance.
  CHECK(wire::consumed_versions_match(declaration));
  auto &spec = std::get<wire::JsonObject>(
      mutable_field(declaration, "spec_versions").storage);
  auto &graph = mutable_field(spec, "graph");
  graph = {.storage = std::string("residual_swiglu_mlp_v2")};
  // A changed used version refuses.
  CHECK_FALSE(wire::consumed_versions_match(declaration));
  graph = {.storage = std::string("residual_swiglu_mlp_v1")};
  spec.names.emplace_back("unknown_meaning");
  spec.values.push_back({.storage = std::string("unknown_v1")});
  // An unknown key refuses even beside a legitimate unused meaning.
  CHECK_FALSE(wire::consumed_versions_match(declaration));
  spec.names.pop_back();
  spec.values.pop_back();
  const auto position =
      std::ranges::find(spec.names, std::string_view("graph")) -
      spec.names.begin();
  spec.names.erase(spec.names.begin() + position);
  spec.values.erase(spec.values.begin() + position);
  // A missing used key refuses.
  CHECK_FALSE(wire::consumed_versions_match(declaration));
}
} // namespace
