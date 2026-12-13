#include "doctest/doctest.h"

#include <set>

#include "../../../../test/process_test_support.hpp"
#include "../../../source/runner/training/training_internal.hpp"
#include "../report_surgery.hpp"
#include "../training/train_step_test_support.hpp"
#include "kamerton/runner/train_provenance.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace fixtures = runner::train_step_test_support;
namespace surgery = runner::report_surgery;

[[nodiscard]] ::kamerton::artifacts::ArtifactPayload
producer_payload(detail::JsonValue report) {
  return fixtures::json_input(
      "gradient_snapshot_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      detail::canonicalize_protocol_json(report));
}

TEST_CASE(
    "Should authenticate a producer envelope before interpreting snapshot "
    "authority when a producer envelope is consumed as snapshot authority") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: kamerton::contracts::protocol::parse_request exercises the stated
  // case inputs.
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(
          runner::test_support::request_json("backward")));
  const auto bytes = runner::test_support::success_report(request);
  const auto &verbs = ::kamerton::runner::gradient_snapshot_producer_verbs;
  const auto payload = fixtures::json_input(
      "gradient_snapshot_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id, bytes);
  const auto decoded = detail::read_successful_producer_report(payload, verbs);
  // Then: the checks verify authenticate a producer envelope before
  // interpreting snapshot authority.
  CHECK(detail::canonicalize_protocol_json(decoded) == bytes);
  for (const auto &[field, replacement] :
       {std::pair{"exit_code", "1"}, std::pair{"status", "\"failed\""},
        std::pair{"verb", "\"unknown\""},
        std::pair{"request_sha256", "\"bad\""},
        std::pair{"contract_id", "\"unknown\""}}) {
    auto changed = detail::parse_protocol_json(bytes);
    surgery::member(changed, field) =
        detail::parse_protocol_json(runner::test_support::bytes(replacement));
    CHECK_THROWS_AS(static_cast<void>(detail::read_successful_producer_report(
                        producer_payload(std::move(changed)), verbs)),
                    detail::TrainingStateArtifactError);
  }
  auto changed = detail::parse_protocol_json(bytes);
  surgery::member(surgery::member(changed, "provenance"),
                  "selftest") = {.storage = true};
  CHECK_THROWS_AS(static_cast<void>(detail::read_successful_producer_report(
                      producer_payload(std::move(changed)), verbs)),
                  detail::TrainingStateArtifactError);
  changed = detail::parse_protocol_json(bytes);
  auto &object = std::get<detail::JsonObject>(changed.storage);
  object.names.push_back("unknown");
  object.values.push_back({.storage = nullptr});
  CHECK_THROWS_AS(static_cast<void>(detail::read_successful_producer_report(
                      producer_payload(std::move(changed)), verbs)),
                  detail::TrainingStateArtifactError);
}

TEST_CASE("Should retain every content field while excluding the relocatable "
          "path when the same content is relocated to another artifact path") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: fixtures::json_input exercises the stated case inputs.
  const auto artifact = fixtures::json_input(
      "freeze_selection",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      runner::test_support::bytes("{}"));
  auto projected = detail::content_identity(artifact.reference());
  const auto restored = detail::parse_content_identity(projected);
  // Then: the checks verify retain every content field while excluding the
  // relocatable path.
  CHECK(detail::canonicalize_protocol_json(detail::content_identity(
            restored)) == detail::canonicalize_protocol_json(projected));
  surgery::member(projected, "byte_count") = {.storage = std::string("02")};
  CHECK_THROWS_AS(static_cast<void>(detail::parse_content_identity(projected)),
                  detail::TrainingStateArtifactError);
}

TEST_CASE("Should validate complete inline producer claims without treating "
          "them as build attestation when inline producer identity claims are "
          "complete or malformed") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const std::string digest(64U, 'a');
  const std::string git(40U, 'b');
  const auto text =
      R"({"implementation":{"projection_id":"cpp","family_id":"cpp_hip","engine_id":"cpp_hip","registered":true},"source":{"commit":")" +
      git + R"(","tree":")" + git +
      R"(","roots":["src/cpp/hip"]},"toolchain":[{"name":"compiler","version":"fixture-version"}],"dependency_locks":{"files":[],"absence_reason":"fixture without package dependencies"},"build_artifacts":{"files":[{"path":"/retained/native","sha256":")" +
      digest + R"("}],"absence_reason":null}})";
  auto producer =
      // When: detail::parse_protocol_json exercises the stated case inputs.
      detail::parse_protocol_json(runner::test_support::bytes(text));
  // Then: the checks verify validate complete inline producer claims without
  // treating them as build attestation.
  CHECK_NOTHROW(detail::validate_gradient_producer(producer));
  surgery::member(surgery::member(producer, "implementation"),
                  "registered") = {.storage = false};
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateIdentityError);
  producer = detail::parse_protocol_json(runner::test_support::bytes(text));
  surgery::member(producer,
                  "toolchain") = {.storage = detail::JsonValue::Array{}};
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateArtifactError);
  producer = detail::parse_protocol_json(runner::test_support::bytes(text));
  surgery::member(surgery::member(producer, "source"),
                  "commit") = {.storage = std::string("dirty")};
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateArtifactError);
  producer = detail::parse_protocol_json(runner::test_support::bytes(text));
  surgery::member(surgery::member(producer, "build_artifacts"),
                  "files") = {.storage = detail::JsonValue::Array{}};
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateArtifactError);
  surgery::member(surgery::member(producer, "build_artifacts"),
                  "absence_reason") = {
      .storage =
          std::string("interpreted producer without a persisted binary")};
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateIdentityError);
}

TEST_CASE("Should admit the actual producer roots and reject reversed roots "
          "when a test-built producer publishes its source identity") {
  // Given: the actual retained native build, including family test support.
  auto producer = detail::producer_identity();
  auto &roots = std::get<detail::JsonValue::Array>(
      surgery::member(surgery::member(producer, "source"), "roots").storage);
  std::set<std::string> retained;
  for (const auto &root : roots) {
    retained.insert(std::get<std::string>(root.storage));
  }
  CHECK(retained.contains(
      "src/cpp/hip/tests/runner/producer/producer_report_tests.cpp"));
  for (const std::string_view required :
       kamerton::test::process::shared_producer_source_roots) {
    CHECK(retained.contains(std::string(required)));
  }
  for (const std::string_view excluded :
       kamerton::test::process::excluded_producer_source_directories) {
    CHECK_FALSE(retained.contains(std::string(excluded)));
  }
  // When: the ordinary snapshot reader authenticates the producer.
  // Then: the complete ordered list admits, but reversed or repeated roots do
  // not; neither the source closure nor the reader's execution law is weakened.
  CHECK_NOTHROW(detail::validate_gradient_producer(producer));
  std::swap(roots.front(), roots.back());
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateArtifactError);
  std::swap(roots.front(), roots.back());
  roots.push_back(roots.back());
  CHECK_THROWS_AS(detail::validate_gradient_producer(producer),
                  detail::TrainingStateArtifactError);
}

} // namespace
