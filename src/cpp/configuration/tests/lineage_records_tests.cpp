#include "doctest/doctest.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../test/current_configuration_test_support.hpp"
#include "../../test/protocol_json_test_support.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/configuration/optimizer_state_descriptor.hpp"
#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

namespace record = kamerton::configuration;
namespace support = kamerton::configuration::test_support;

namespace {
namespace json = kamerton::contracts::protocol::detail;
namespace reset = kamerton::contracts::optimizer_reset;
namespace artifact = kamerton::optimizer::representation;

std::vector<std::byte> semantic_bytes(bool initialization) {
  if (initialization) {
    const auto configuration = support::admit(support::training_text);
    const auto initialization_state = support::initialization(7U);
    return record::make_initialization_record(
               configuration.model_configuration(), initialization_state,
               {record::InitializationTensorRole::parameters, "parameters.tpk",
                16U, std::string(64U, 'a')},
               std::string(64U, 'c'), std::nullopt)
        .canonical_bytes();
  }
  const std::string identity(64U, 'a');
  return artifact::encode_event(reset::Event{
      .action_identity_sha256 = identity,
      .initialization_event_identity_sha256 = identity,
      .policy_identity_sha256 = std::nullopt,
      .parameter_seed = "0x0000000000000007",
      .optimizer_variant = "adamw32",
      .selected_slices = {{.selection = {{0U, 1U}, 5U, 1U},
                           .up_projection_row_sha256 = identity,
                           .gate_projection_row_sha256 = identity,
                           .down_projection_column_sha256 = identity}},
      .pre_parameter_generation_id = identity,
      .post_parameter_generation_id = std::string(64U, 'b'),
      .pre_generation_ledger_sha256 = identity,
      .post_generation_ledger_sha256 = std::string(64U, 'c')});
}

using kamerton::test::erase_field;
using kamerton::test::mutable_field;

json::JsonObject &object_field(json::JsonObject &parent, std::string_view key) {
  return std::get<json::JsonObject>(mutable_field(parent, key).storage);
}

bool semantic_record_admitted(std::span<const std::byte> bytes,
                              bool initialization) {
  const auto digest = kamerton::cryptography::sha256_hex(bytes);
  try {
    if (initialization) {
      static_cast<void>(
          record::parse_initialization_record(bytes, bytes.size(), digest));
    } else {
      static_cast<void>(artifact::decode_event(bytes, bytes.size(), digest));
    }
    return true;
  } catch (const record::ConfigurationError &) {
    return false;
  } catch (const artifact::ArtifactError &) {
    return false;
  }
}
} // namespace

TEST_SUITE("semantic_init_reset") {
  TEST_CASE("Should reject document fingerprints when a semantic identity is "
            "requested") {
    // Given: bare revisions, both source-digest widths, and non-ASCII/non-label
    // text.
    for (const auto &value :
         {std::string(), std::string("5"), std::string(40U, 'a'),
          std::string(64U, 'b'), std::string("not a label"),
          std::string(1U, static_cast<char>(0xff))}) {
      // When: the single family label predicate classifies them.
      // Then: none can serve as a semantic identity.
      CHECK_FALSE(record::is_semantic_version(value));
    }
    CHECK(record::is_semantic_version("h_fanin_d1_v1"));
  }

  TEST_CASE("Should retain actual producer subset comparison when uniform "
            "record validation is added") {
    // Given: this configured build's actual declaration and a known unconsumed
    // format.
    auto producer = json::consumed_versions();
    auto &formats = object_field(producer, "file_format_versions");
    REQUIRE(
        std::ranges::find(formats.names, std::string_view("suite_manifest")) ==
        formats.names.end());
    formats.names.emplace_back("suite_manifest");
    formats.values.push_back({.storage = std::string("unconsumed_suite_v9")});
    // When: the existing producer reader compares actual used meanings.
    // Then: a changed known-unused value stays opaque; uniform record rules do
    // not leak here.
    CHECK(json::consumed_versions_match(producer));
    mutable_field(formats, "configuration").storage =
        std::string("changed_configuration_v9");
    CHECK_FALSE(json::consumed_versions_match(producer));
  }

  TEST_CASE("Should publish uniform semantic maps when current lineage records "
            "are written") {
    // Given: authored references and state identities, with no golden or device
    // work.
    for (const bool initialization : {true, false}) {
      const auto bytes = semantic_bytes(initialization);
      // When: the real family writer and authenticated reader exchange the
      // current shape.
      CHECK(semantic_record_admitted(bytes, initialization));
      auto document = json::parse_protocol_json(bytes);
      auto &root = std::get<json::JsonObject>(document.storage);
      // Then: each uniform roster is complete, not an engine's smaller producer
      // subset.
      using Names = std::vector<std::string>;
      const auto require_names = [&](std::string_view key,
                                     const Names &expected) {
        CHECK(object_field(root, key).names == expected);
      };
      require_names("spec_versions",
                    initialization
                        ? Names{"graph", "initialization", "parameter_roles"}
                        : Names{"graph", "initialization", "neuron_reset_prng",
                                "optimizer_age", "parameter_roles",
                                "update_cohorts"});
      require_names(
          "file_format_versions",
          initialization
              ? Names{"configuration", "initialization_record", "tensorpack"}
              : Names{"configuration", "initialization_record",
                      "neuron_reset_event", "neuron_reset_generation_ledger",
                      "optimizer_fp32", "optimizer_q8", "optimizer_state",
                      "tensorpack"});
      require_names("protocol_versions", {"engine"});
      CHECK(std::ranges::find(root.names, initialization ? "prng_decision"
                                                         : "decision_sha256") ==
            root.names.end());
    }
    CHECK(record::initialization_semantics_id() == "h_fanin_d1_v1");
    CHECK(record::optimizer_reset_prng_semantics_id() ==
          "philox4x32_10_explicit_neuron_reset_v1");
  }

  TEST_CASE("Should refuse missing unknown and changed meanings when semantic "
            "record maps are authenticated") {
    // Given: each current record and each of its three independently required
    // maps.
    for (const bool initialization : {true, false}) {
      const auto bytes = semantic_bytes(initialization);
      for (const auto name :
           {"file_format_versions", "protocol_versions", "spec_versions"}) {
        for (const auto mutation :
             {"missing_map", "missing_key", "unknown_key", "changed_value",
              "revision_value", "digest_value", "wrong_type"}) {
          CAPTURE(initialization);
          CAPTURE(name);
          CAPTURE(mutation);
          auto changed = json::parse_protocol_json(bytes);
          auto &root = std::get<json::JsonObject>(changed.storage);
          // When: one otherwise authentically hashed current map is malformed.
          if (std::string_view(mutation) == "missing_map") {
            erase_field(root, name);
          } else {
            auto &value = mutable_field(root, name);
            auto &map = std::get<json::JsonObject>(value.storage);
            const std::string_view kind(mutation);
            if (kind == "missing_key") {
              erase_field(map, map.names.front());
            } else if (kind == "unknown_key") {
              map.names.front() = "unknown_meaning";
            } else if (kind == "wrong_type") {
              value.storage = true;
            } else {
              map.values.front().storage = kind == "revision_value" ? "5"
                                           : kind == "digest_value"
                                               ? std::string(64U, 'a')
                                               : "different_semantics_v1";
            }
          }
          // Then: neither a document fingerprint nor any
          // omitted/unknown/changed uniform meaning is admitted.
          CHECK_FALSE(semantic_record_admitted(
              json::canonicalize_protocol_json(changed), initialization));
        }
      }
    }
  }

  TEST_CASE("Should refuse decision-bound shapes when semantic lineage is "
            "required") {
    // Given: the same artifact, seed, action and state identities in a
    // decision-bound record.
    for (const bool initialization : {true, false}) {
      auto changed = json::parse_protocol_json(semantic_bytes(initialization));
      auto &root = std::get<json::JsonObject>(changed.storage);
      for (const auto name :
           {"file_format_versions", "protocol_versions", "spec_versions"}) {
        erase_field(root, name);
      }
      json::JsonObject decision_bound;
      if (initialization) {
        decision_bound.names = {"decision_id", "revision", "sha256"};
        decision_bound.values = {
            {.storage = std::string("PRNG-001")},
            {.storage = json::JsonNumber{.lexeme = "4", .value = 4.0}},
            {.storage = std::string("e96ef44213168caaaa07b354441545660c5ef5e37e"
                                    "dc9bc85301e6b4c47dc0da")}};
      } else {
        decision_bound.names = {"OPT-AGE-001", "PRNG-001"};
        decision_bound.values = {
            {.storage = std::string("cc467faba3601ecf3775913b3677d2eb8b7a7cc48d"
                                    "33a4737de4745c78a1d54e")},
            {.storage = std::string("e96ef44213168caaaa07b354441545660c5ef5e37e"
                                    "dc9bc85301e6b4c47dc0da")}};
      }
      root.names.emplace_back(initialization ? "prng_decision"
                                             : "decision_sha256");
      root.values.push_back({.storage = std::move(decision_bound)});
      // When: the decision-bound document is canonical and its exact outer hash
      // authenticates.
      const auto bytes = json::canonicalize_protocol_json(changed);
      // Then: only the semantic lineage shape is admitted; there is no alias,
      // converter or hash-based fallback.
      CHECK_FALSE(semantic_record_admitted(bytes, initialization));
    }
  }

  TEST_CASE("Should compare every uniform meaning when the optimizer variant "
            "uses FP32 state") {
    // Given: both persisted record shapes, including the full uniform event
    // roster.
    for (const bool initialization : {true, false}) {
      const auto original =
          json::parse_protocol_json(semantic_bytes(initialization));
      const auto &root = std::get<json::JsonObject>(original.storage);
      for (const auto category :
           {"file_format_versions", "protocol_versions", "spec_versions"}) {
        auto copy = root;
        const auto &map = object_field(copy, category);
        for (const auto &meaning : map.names) {
          CAPTURE(initialization);
          CAPTURE(category);
          CAPTURE(meaning);
          auto changed = original;
          auto &changed_root = std::get<json::JsonObject>(changed.storage);
          auto &changed_map = object_field(changed_root, category);
          // When: even an event format not selected by this optimizer has a
          // changed value.
          mutable_field(changed_map, meaning).storage =
              std::string("different_semantics_v1");
          // Then: the uniform record has no known-unused waiver (producer
          // subsets are distinct).
          CHECK_FALSE(semantic_record_admitted(
              json::canonicalize_protocol_json(changed), initialization));
        }
      }
    }
  }
}

TEST_CASE(
    "Should authenticate shared lineage when execution remains backend-free") {
  // Given: exact model and request-owned seed with two declared byte members.
  const auto configuration = support::admit(support::training_text);
  const auto initialization = support::initialization(7U);
  const record::InitializationTensorReference parameters(
      record::InitializationTensorRole::parameters, "parameters.tensorpack",
      16U, std::string(64U, 'a'));
  const record::InitializationTensorReference state(
      record::InitializationTensorRole::optimizer_state, "state.tensorpack",
      32U, std::string(64U, 'b'));

  // When: the shared codec creates and authenticates its closed wire record.
  const auto lineage = record::make_initialization_record(
      configuration.model_configuration(), initialization, parameters,
      std::string(64U, 'c'), state);
  const auto parsed = record::parse_initialization_record(
      lineage.canonical_bytes(), lineage.canonical_bytes().size(),
      lineage.sha256());

  // Then: seed, model projection, bytes, and each role remain exact.
  CHECK(parsed.parameter_seed() == 7U);
  CHECK(parsed.model_sha256() ==
        record::model_sha256(configuration.model_configuration()));
  CHECK(parsed.canonical_bytes() == lineage.canonical_bytes());
  REQUIRE(parsed.initial_state_tensorpack().has_value());
  CHECK(parsed.initial_state_tensorpack()->sha256() == state.sha256());
  CHECK_THROWS_AS(static_cast<void>(record::parse_initialization_record(
                      lineage.canonical_bytes(),
                      lineage.canonical_bytes().size(), std::string(64U, '0'))),
                  record::ConfigurationError);
}

TEST_CASE("Should preserve member identities when an optimizer descriptor "
          "round-trips") {
  // Given: a typed compatibility projection and exact state/ledger member
  // identities.
  const auto configuration = support::admit(support::training_text);
  const record::OptimizerStateDescriptor descriptor{
      .configuration_sha256 = configuration.configuration_sha256(),
      .compatibility = record::optimizer_state_compatibility(configuration),
      .optimizer_variant = record::OptimizerVariant::adamw32,
      .parameter_generation_id = std::string(64U, 'a'),
      .neuron_reset_generation_ledger =
          record::PayloadIdentity(32U, std::string(64U, 'b')),
      .state_tensorpack = record::PayloadIdentity(64U, std::string(64U, 'c')),
  };

  // When: one canonical descriptor is encoded and authenticated.
  const auto bytes = record::encode_optimizer_state_descriptor(descriptor);
  const auto parsed = record::decode_optimizer_state_descriptor(
      bytes, record::payload_identity(bytes));

  // Then: exact run provenance and independent state compatibility both
  // survive.
  CHECK(parsed.configuration_sha256 == descriptor.configuration_sha256);
  CHECK_FALSE(parsed.compatibility.first_difference(descriptor.compatibility)
                  .has_value());
  CHECK(parsed.neuron_reset_generation_ledger ==
        descriptor.neuron_reset_generation_ledger);
  CHECK(parsed.state_tensorpack == descriptor.state_tensorpack);
  CHECK(record::encode_optimizer_state_descriptor(parsed) == bytes);
  CHECK_THROWS_AS(
      static_cast<void>(record::decode_optimizer_state_descriptor(
          bytes, record::PayloadIdentity(bytes.size(), std::string(64U, '0')))),
      record::ConfigurationError);
}
