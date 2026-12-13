#include "doctest/doctest.h"

#include "../source/protocol/selftest_input_internal.hpp"
#include "protocol_json_test_support.hpp"

#include <algorithm>
#include <array>
#include <string>

#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"
#include "kamerton/contracts/protocol/selftest_inventory.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace {
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;

using kamerton::contracts::protocol::test_support::append_field;
using kamerton::contracts::protocol::test_support::erase_field;
using kamerton::contracts::protocol::test_support::mutable_field;

wire::JsonValue generation() {
  // Synthetic schema control only: these are not producer locators or goldens.
  wire::JsonValue result{.storage = wire::consumed_versions()};
  append_field(result, "generator_id",
               {.storage = std::string("unit_test_generator")});
  append_field(result, "canonical_numerics_id",
               {.storage = std::string("unit_test_v1")});
  append_field(result, "input_files",
               {.storage = wire::JsonValue::Array{
                    {.storage = std::string("spec/decisions/GRAPH-001.json")},
                    {.storage = std::string("spec/versions.json")}}});
  return result;
}

protocol::ArtifactReference selected(std::span<const std::byte> bytes,
                                     std::string_view contract) {
  return {"unit_input",
          std::string(contract),
          "application/json",
          "unit.json",
          std::to_string(bytes.size()),
          kamerton::cryptography::sha256_hex(bytes)};
}

TEST_SUITE("current_generation") {
  TEST_CASE("Should validate current artifact provenance when source files "
            "replace static pins") {
    // Given: authored current metadata, with one genuine runtime input
    // identity.
    const std::string digest(64U, 'a');
    const std::string body =
        "{\"role\":\"case_manifest\",\"contract_id\":\"kamerton:case_manifest:"
        "1.0\","
        "\"media_type\":\"application/json\",\"path\":\"objects/sha256/aa/" +
        digest + "\",\"byte_count\":\"1\",\"sha256\":\"" + digest +
        "\",\"provenance\":{\"producer_id\":\"unit_generator\","
        "\"input_files\":[\"canonical-reference/"
        "generate.py\"],\"input_sha256\":[\"" +
        digest + "\"]}}";
    const auto original =
        wire::parse_protocol_json(std::as_bytes(std::span(body)));
    // When: the ordinary route-reference parser validates the current metadata.
    const auto accepted =
        protocol::selftest_input_internal::reference(original);
    // Then: runtime identities survive and adjacent old-shape or malformed
    // provenance refuses.
    CHECK(accepted.sha256() == digest);
    for (const unsigned defect : {0U, 1U, 2U, 3U}) {
      CAPTURE(defect);
      auto changed = original;
      auto &provenance = mutable_field(changed, "provenance");
      if (defect == 0U) {
        append_field(provenance, "producer_revision_sha256",
                     {.storage = digest});
      } else if (defect == 1U) {
        mutable_field(provenance, "input_files").storage =
            wire::JsonValue::Array{{.storage = std::string("../outside")}};
      } else if (defect == 2U) {
        auto &inputs = std::get<wire::JsonValue::Array>(
            mutable_field(provenance, "input_sha256").storage);
        inputs.push_back(inputs.front());
      } else {
        mutable_field(provenance, "producer_id").storage =
            std::string("not an identifier");
      }
      CHECK_THROWS_AS(
          static_cast<void>(
              protocol::selftest_input_internal::reference(changed)),
          protocol::ProtocolError);
    }
  }

  TEST_CASE("Should admit authenticated provenance when current consumed "
            "meanings agree") {
    // Given: complete generator metadata with actual consumed meanings.
    auto value = generation();
    const auto original = wire::canonicalize_protocol_json(value);
    // When: the reader validates identifiers, input files and used semantics.
    CHECK_NOTHROW(wire::require_generation_identity(value));
    // Then: admission does not rewrite the generator metadata.
    CHECK(wire::canonicalize_protocol_json(value) == original);
  }

  TEST_CASE("Should enforce the actual subset when generation includes known "
            "unused meanings") {
    // Given: a known suite format not consumed by the C++ family.
    auto value = generation();
    append_field(mutable_field(value, "file_format_versions"), "suite_manifest",
                 {.storage = std::string("kamerton:suite_manifest:99.0")});
    // When: the original generation carries a different unused semantic
    // version.

    // Then: it stays opaque, while changed/missing used or unknown meanings
    // refuse.
    CHECK_NOTHROW(wire::require_generation_identity(value));
    for (const unsigned defect : {0U, 1U, 2U, 3U}) {
      CAPTURE(defect);
      auto changed = value;
      if (defect == 0U) {
        mutable_field(mutable_field(changed, "spec_versions"), "graph")
            .storage = std::string("other_graph_v1");
      } else if (defect == 1U) {
        erase_field(mutable_field(changed, "spec_versions"), "graph");
      } else if (defect == 2U) {
        append_field(mutable_field(changed, "spec_versions"), "unknown_meaning",
                     {.storage = std::string("unknown_v1")});
      } else {
        mutable_field(mutable_field(changed, "file_format_versions"),
                      "suite_manifest")
            .storage = std::string(64U, 'a');
      }
      CHECK_THROWS_AS(wire::require_generation_identity(changed),
                      protocol::ProtocolError);
    }
  }

  TEST_CASE("Should reject unknown or incomplete metadata when current "
            "generation fields are required") {
    // Given: each field in the closed generation representation.
    const auto original = generation();
    const auto &fields = std::get<wire::JsonObject>(original.storage).names;
    for (const auto &name : fields) {
      CAPTURE(name);
      auto changed = original;
      erase_field(changed, name);
      // When: a required field is missing.
      // Then: no digest-only or dual-shape admission occurs.
      CHECK_THROWS_AS(wire::require_generation_identity(changed),
                      protocol::ProtocolError);
    }
    for (const std::string name : {"unregistered_field", "another_field"}) {
      auto changed = original;
      append_field(changed, name, {.storage = std::string(40U, 'b')});
      CAPTURE(name);
      CHECK_THROWS_AS(wire::require_generation_identity(changed),
                      protocol::ProtocolError);
    }
  }

  TEST_CASE("Should reject malformed identifiers when metadata is read") {
    // Given: each identifier field in otherwise valid generation metadata.
    for (const std::string_view name :
         {"generator_id", "canonical_numerics_id"}) {
      CAPTURE(name);
      auto value = generation();
      // When: an identifier has invalid spelling or the wrong JSON type.
      mutable_field(value, name).storage = std::string("INVALID");
      // Then: neither malformed representation is admitted.
      CHECK_THROWS_AS(wire::require_generation_identity(value),
                      protocol::ProtocolError);
      mutable_field(value, name).storage = nullptr;
      CHECK_THROWS_AS(wire::require_generation_identity(value),
                      protocol::ProtocolError);
    }
  }

  TEST_CASE("Should reject invalid input files when metadata is read") {
    // Given: invalid paths and malformed input-file collections.
    // When: each defect replaces the corresponding valid metadata field.
    // Then: the generation reader refuses every invalid representation.
    for (const std::string_view invalid :
         {"", "/absolute", "../outside", "spec//empty", "spec/./dot",
          "spec/../parent", "spec\\windows"}) {
      CAPTURE(invalid);
      auto value = generation();
      mutable_field(value, "input_files").storage =
          wire::JsonValue::Array{{.storage = std::string(invalid)}};
      CHECK_THROWS_AS(wire::require_generation_identity(value),
                      protocol::ProtocolError);
    }
    for (const unsigned defect : {0U, 1U, 2U, 3U, 4U}) {
      auto value = generation();
      auto &inputs = std::get<wire::JsonValue::Array>(
          mutable_field(value, "input_files").storage);
      if (defect == 0U) {
        inputs.clear();
      } else if (defect == 1U) {
        inputs.push_back(inputs.back());
      } else if (defect == 2U) {
        std::ranges::reverse(inputs);
      } else if (defect == 3U) {
        inputs.front().storage = nullptr;
      } else {
        mutable_field(value, "input_files").storage = nullptr;
      }
      CAPTURE(defect);
      CHECK_THROWS_AS(wire::require_generation_identity(value),
                      protocol::ProtocolError);
    }
  }

  TEST_CASE("Should validate generation before extraction when an "
            "authenticated inventory reaches the family reader") {
    // Given: a synthetic envelope only; no retained corpus bytes or output pins
    // change.
    wire::JsonValue document{.storage = wire::JsonObject{}};
    append_field(
        document, "contract_id",
        {.storage = std::string(protocol::engine_protocol_contract_id)});
    append_field(document, "artifact_set_kind",
                 {.storage = std::string("selftest_fixture_inventory")});
    append_field(document, "generation_identity", generation());
    append_field(document, "artifacts", {.storage = wire::JsonValue::Array{}});
    auto bytes = wire::canonicalize_protocol_json(document);
    // When: the byte-authenticated envelope passes generation but lacks common
    // rows.

    // Then: the next existing extraction check is reached, not a provenance
    // refusal.
    CHECK_THROWS_WITH_AS(
        static_cast<void>(wire::declared_common_selftest_rows(
            bytes, selected(bytes, protocol::engine_protocol_contract_id))),
        "shared common selftest inventory is missing field common_rows",
        protocol::ProtocolError);
    mutable_field(mutable_field(document, "generation_identity"),
                  "generator_id")
        .storage = std::string("INVALID");
    bytes = wire::canonicalize_protocol_json(document);
    CHECK_THROWS_WITH_AS(
        static_cast<void>(wire::declared_common_selftest_rows(
            bytes, selected(bytes, protocol::engine_protocol_contract_id))),
        doctest::Contains("Selftest generation metadata is invalid"),
        protocol::ProtocolError);
  }

  TEST_CASE("Should validate generation before role selection when an "
            "authenticated case reaches the graph reader") {
    // Given: a closed synthetic case with no graph tensors to extract.
    wire::JsonValue document{.storage = wire::JsonObject{}};
    for (const std::string name :
         {"artifact_set_kind", "case_id", "golden_status", "numeric_mode",
          "roster_id", "variant_id"}) {
      append_field(document, name, {.storage = std::string("unit_test")});
    }
    append_field(document, "contract_id",
                 {.storage = std::string("kamerton:case_manifest:1.0")});
    append_field(document, "artifacts", {.storage = wire::JsonValue::Array{}});
    append_field(document, "comparison_sites",
                 {.storage = wire::JsonValue::Array{}});
    append_field(document, "generation_identity", generation());
    auto bytes = wire::canonicalize_protocol_json(document);
    protocol::GraphSelftestTemplate request{
        .numeric_mode = "fp32",
        .case_manifest = selected(bytes, "kamerton:case_manifest:1.0")};
    // When: generation is valid, the existing unrelated case-role guard runs
    // next.

    // Then: a used-meaning mutation and genuine checksum update make generation
    // refuse first.
    CHECK_THROWS_WITH_AS(
        static_cast<void>(
            protocol::decode_graph_selftest_sources(bytes, request)),
        "retained route selftest input is invalid", protocol::ProtocolError);
    mutable_field(mutable_field(mutable_field(document, "generation_identity"),
                                "spec_versions"),
                  "graph")
        .storage = std::string("other_graph_v1");
    bytes = wire::canonicalize_protocol_json(document);
    request.case_manifest = selected(bytes, "kamerton:case_manifest:1.0");
    CHECK_THROWS_WITH_AS(
        static_cast<void>(
            protocol::decode_graph_selftest_sources(bytes, request)),
        doctest::Contains("Selftest generation metadata is invalid"),
        protocol::ProtocolError);
  }
}
} // namespace
