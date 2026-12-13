#include "doctest/doctest.h"

#include "../../source/runner/training/training_internal.hpp"
#include "apply_optimizer/apply_optimizer_test_support.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "producer_build.hpp"
#include "report_surgery.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace engine = kamerton::hip::engine;
namespace detail = runner::detail;
namespace support = runner::apply_optimizer_test_support;
namespace training = runner::train_step_test_support;
namespace surgery = runner::report_surgery;

[[nodiscard]] std::size_t admit(const support::ApplyFixture &fixture) {
  const auto request = support::request_for(fixture);
  const auto configuration = detail::admit_configuration(request);
  const auto &parameters = training::named(fixture.inputs, "parameters");
  auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                       parameters.reference().sha256());
  const auto gradients =
      detail::admit_gradient_snapshot(request, fixture.inputs, owner);
  const auto state = detail::admit_snapshot_training_state(
      configuration, owner.parameter_registry(), fixture.inputs);
  if (state.optimizer_state().parameter_generation_identity() !=
      gradients.gradients.source_parameter_generation_identity()) {
    throw std::runtime_error("snapshot and optimizer generations did not join");
  }
  return gradients.gradients.entries().size();
}

TEST_CASE("Should admit a real ordinary backward producer before consuming its "
          "gradient state when ordinary backward output supplies the selected "
          "gradient snapshot") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const bool bf16 : {true}) {
    CAPTURE(bf16);
    // When: support::initial_fixture exercises the stated case inputs.
    const auto fixture = support::initial_fixture({.bf16 = bf16,
                                                   .loss = "mean_squared_error",
                                                   .optimizer = "adamw32",
                                                   .width = 16U});
    // Then: the checks verify admit a real ordinary backward producer before
    // consuming its gradient state.
    const auto report = detail::parse_protocol_json(
        training::named(fixture.inputs, "gradient_snapshot_report").bytes());
    const auto &snapshot = surgery::element(
        surgery::member(surgery::member(report, "provenance"), "snapshots"),
        0U);
    // Exact consumed meanings replace local rule-file fingerprints.
    CHECK(::kamerton::contracts::protocol::detail::consumed_versions_match(
        detail::require_object(snapshot, "snapshot")));
    CHECK(admit(fixture) > 0U);
  }
}

TEST_CASE(
    "Should refuse checksummed snapshot substitutions before optimizer work "
    "when a checksummed gradient snapshot substitutes authenticated content") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto original = support::initial_fixture({.bf16 = true,
                                                  .loss = "mean_squared_error",
                                                  .optimizer = "adamw32",
                                                  .width = 16U});
  const auto &report =
      training::named(original.inputs, "gradient_snapshot_report");
  for (const auto field :
       {"configuration_sha256", "parameter_inventory_sha256",
        "parameter_fingerprint_sha256", "parameter_generation_id"}) {
    auto fixture = original;
    // When: detail::parse_protocol_json exercises the stated case inputs.
    auto document = detail::parse_protocol_json(report.bytes());
    auto &snapshot = surgery::element(
        surgery::member(surgery::member(document, "provenance"), "snapshots"),
        0U);
    surgery::member(snapshot, field) = {.storage = std::string(64U, '0')};
    fixture.inputs.back() = training::json_input(
        "gradient_snapshot_report",
        ::kamerton::contracts::protocol::engine_protocol_contract_id,
        detail::canonicalize_protocol_json(document));
    // Then: the checks verify refuse checksummed snapshot substitutions before
    // optimizer work.
    CHECK_THROWS_AS(static_cast<void>(admit(fixture)),
                    detail::TrainingStateIdentityError);
  }
}

TEST_CASE("Should distinguish malformed snapshot identities from well formed "
          "foreign identities when ordinary apply refuses") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto original = support::initial_fixture({.bf16 = true,
                                                  .loss = "mean_squared_error",
                                                  .optimizer = "adamw32",
                                                  .width = 16U});
  for (const bool malformed : {false, true}) {
    for (const auto field : {"configuration_sha256", "parameter_generation_id",
                             "parameter_fingerprint_sha256"}) {
      auto fixture = original;
      auto document =
          // When: detail::parse_protocol_json exercises the stated case inputs.
          detail::parse_protocol_json(fixture.inputs.back().bytes());
      auto &snapshot = surgery::element(
          surgery::member(surgery::member(document, "provenance"), "snapshots"),
          0U);
      surgery::member(snapshot,
                      field) = {.storage = malformed ? std::string("invalid")
                                                     : std::string(64U, '0')};
      fixture.inputs.back() = training::json_input(
          "gradient_snapshot_report",
          ::kamerton::contracts::protocol::engine_protocol_contract_id,
          detail::canonicalize_protocol_json(document));
      const auto result = runner::execute_request(support::request_for(fixture),
                                                  fixture.inputs);
      // Then: the checks verify distinguish malformed snapshot identities from
      // well formed foreign identities.
      CHECK(result.exit_code() == (malformed ? 4U : 2U));
      CHECK(result.outputs().empty());
    }
  }
}

TEST_CASE(
    "Should classify malformed inventory extents order dtype and checksum as "
    "format but self consistent foreign inventory as identity when a snapshot "
    "inventory is malformed or belongs to another model") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto original = support::initial_fixture({.bf16 = true,
                                                  .loss = "mean_squared_error",
                                                  .optimizer = "adamw32",
                                                  .width = 16U});
  for (const unsigned mutation : {0U, 1U, 2U, 3U, 4U, 5U}) {
    auto fixture = original;
    // When: detail::parse_protocol_json exercises the stated case inputs.
    auto document = detail::parse_protocol_json(fixture.inputs.back().bytes());
    auto &snapshot = surgery::element(
        surgery::member(surgery::member(document, "provenance"), "snapshots"),
        0U);
    auto &inventory = surgery::member(snapshot, "payload_inventory_identity");
    auto &records = surgery::member(inventory, "records");
    if (mutation < 2U) {
      surgery::member(surgery::element(records, 0U), "dtype_code") = {
          .storage = detail::JsonNumber{.lexeme = mutation == 0U ? "255" : "7",
                                        .value = mutation == 0U ? 255.0 : 7.0}};
    } else if (mutation == 3U || mutation == 4U) {
      surgery::member(surgery::element(records, 0U),
                      mutation == 3U ? "payload_byte_count"
                                     : "payload_offset_bytes") = {
          .storage = std::string("1")};
    } else if (mutation == 5U) {
      surgery::member(surgery::element(records, 1U), "name") =
          surgery::member(surgery::element(records, 0U), "name");
    }
    surgery::member(inventory, "records_sha256") = {
        .storage = mutation == 2U
                       ? std::string(64U, '0')
                       : kamerton::cryptography::sha256_hex(
                             detail::canonicalize_protocol_json(records))};
    fixture.inputs.back() = training::json_input(
        "gradient_snapshot_report",
        ::kamerton::contracts::protocol::engine_protocol_contract_id,
        detail::canonicalize_protocol_json(document));
    const auto result =
        runner::execute_request(support::request_for(fixture), fixture.inputs);
    // Then: the checks verify classify malformed inventory extents order dtype
    // and checksum as format but self consistent foreign inventory as identity.
    CHECK(result.exit_code() == (mutation == 1U ? 2U : 4U));
    CHECK(result.outputs().empty());
  }
}

} // namespace
