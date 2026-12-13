#include "doctest/doctest.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/runner/ordinary_session.hpp"
#include "protocol_json_test_support.hpp"
#include "runner/shared_ordinary_session_test_support.hpp"
#include "test_assertion_support.hpp"

namespace {
namespace session = kamerton::runner::ordinary_session;
namespace json = kamerton::contracts::protocol::detail;
namespace protocol = kamerton::contracts::protocol;
namespace artifacts = kamerton::artifacts;
using MetadataFixture =
    kamerton::test::ordinary_session_support::SourceBindingFixture;
} // namespace

TEST_CASE("Should retain full source carrier when exact metadata joins "
          "compiled facts") {
  // Given: current compiled meanings and explicit test-only source facts.
  MetadataFixture fixture;
  const auto carrier = fixture.carrier();
  const auto reference = fixture.retain(carrier);
  // When: the family authenticates the exact private artifact and all fields.
  const auto admitted = session::authenticate_source_binding(
      fixture.root(), reference, fixture.compiled());
  // Then: READY can carry the complete original carrier, not a source summary.
  CHECK(json::canonicalize_protocol_json(admitted) ==
        json::canonicalize_protocol_json(carrier));
}

TEST_CASE(
    "Should refuse source carrier when a bound fact or consumed map differs") {
  // Given: each retained carrier is authentic bytes but one authority field
  // differs.
  const std::array<std::string_view, 5U> fields{
      "source_tree", "source_object_format", "source_commit",
      "source_input_paths", "protocol_versions"};
  for (const auto field : fields) {
    CAPTURE(field);
    MetadataFixture fixture;
    auto carrier = fixture.carrier();
    if (field == "source_input_paths") {
      kamerton::test::mutable_field(carrier, field) = {
          .storage = json::JsonValue::Array{}};
    } else if (field == "protocol_versions") {
      kamerton::test::mutable_field(carrier,
                                    field) = {.storage = json::JsonObject{}};
    } else {
      kamerton::test::mutable_field(carrier,
                                    field) = {.storage = std::string(40U, 'c')};
    }
    const auto reference = fixture.retain(carrier);
    // When: exact byte authentication succeeds but the compiled-fact join runs.
    try {
      static_cast<void>(session::authenticate_source_binding(
          fixture.root(), reference, fixture.compiled()));
      FAIL("changed source authority must refuse");
    } catch (const session::SessionError &error) {
      // Then: no changed field can become source proof through caller metadata.
      CHECK(error.exit_code() == 4U);
    }
  }
}

TEST_CASE(
    "Should refuse source artifact when its final path is a symbolic link") {
  // Given: a valid carrier is reachable only through a replaced final basename.
  MetadataFixture fixture;
  const auto reference = fixture.retain(fixture.carrier());
  std::filesystem::rename(fixture.root() / "source-binding.json",
                          fixture.root() / "retained.json");
  std::filesystem::create_symlink("retained.json",
                                  fixture.root() / "source-binding.json");
  // When: the family opens the private fixed source artifact.
  // Then: a matching payload/digest never authorizes following a link.
  CHECK_THROWS_AS(static_cast<void>(session::authenticate_source_binding(
                      fixture.root(), reference, fixture.compiled())),
                  session::SessionError);
}

TEST_CASE("Should refuse source artifact when a directory ancestor is a "
          "symbolic link") {
  // Given: exact source bytes and a linked request-directory alias.
  MetadataFixture fixture;
  const auto reference = fixture.retain(fixture.carrier());
  const auto alias = fixture.root() / "linked";
  std::filesystem::create_directory_symlink(fixture.root(), alias);
  // When: an otherwise matching reference is resolved under that alias.
  // Then: the metadata reader refuses the linked ancestor before reading bytes.
  CHECK_THROWS_AS(static_cast<void>(session::authenticate_source_binding(
                      alias, reference, fixture.compiled())),
                  session::SessionError);
}

TEST_CASE(
    "Should bind actual committed report when FINISH asks for its reference") {
  // Given: an actually retained successful canonical report in the request
  // root.
  MetadataFixture fixture;
  const auto retained = json::canonicalize_protocol_json(json::JsonValue{
      .storage =
          json::JsonObject{.names = {"status"},
                           .values = {{.storage = std::string("success")}}}});
  fixture.write("report.json", retained);
  const artifacts::ArtifactPayload expected(
      protocol::OutputDeclaration(
          "report", std::string(protocol::engine_protocol_contract_id),
          "application/json", "report.json"),
      retained);
  // When: the family rereads the already-committed metadata itself.
  const auto reference = session::committed_report_reference(
      fixture.root(), fixture.root() / "report.json");
  // Then: extent and digest come from the real bytes, through the artifact
  // owner.
  const auto &object = json::require_object(reference, "report reference");
  CHECK(session::detail::text(object, "byte_count") ==
        expected.reference().byte_count());
  CHECK(session::detail::text(object, "sha256") ==
        expected.reference().sha256());
}
