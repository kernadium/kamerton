#include "doctest/doctest.h"

#include "../../source/runner/capability/resident_probe_control.hpp"
#include "../runner/process_fixture_support.hpp"
#include "kamerton/kokkos/runner/application.hpp"

namespace {
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace runner = kamerton::kokkos::runner;
namespace wire = fixture::wire;

TEST_CASE("Should fail capability discovery when a physical owner returns a "
          "planted cached prediction") {
  // Given: the actual image-owned resources and real runtime/storage
  // observations.
  auto document = fixture::json(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"capability_evidence","path":"outputs/capability.json"}],"inputs":[],"output_directory":"outputs","request_id":"physical_cached_probe","requested_execution":{},"verb":"capabilities"})");
  fixture::replace(
      document, "requested_execution",
      fixture::execution(fixture::configuration::NumericDataType::fp32));
  const auto request = fixture::protocol::parse_request(
      wire::canonicalize_protocol_json(document));
  const std::array<std::string, 6U> argv{"kamerton-engine-cpp_kokkos",
                                         "capabilities",
                                         "--request",
                                         "request.json",
                                         "--report",
                                         "outputs/report.json"};
  const runner::detail::ResidentProbeCachedReturnControl control;
  // When: the ordinary application executes the real native probe with one
  // cached-return branch.
  const auto result = runner::execute_request(request, {}, argv);
  const auto report = wire::parse_protocol_json(result.report_bytes());
  const auto &root = wire::require_object(report, "report");
  const auto &error =
      wire::require_object(wire::required(root, "error", "report"), "error");
  // Then: discovery fails closed, publishes no support evidence and cannot
  // claim not_started.
  CHECK(result.exit_code() == 1U);
  CHECK(result.outputs().empty());
  CHECK(wire::require_string(wire::required(error, "reason_code", "error"),
                             "reason") == "runtime_failure");
  CHECK(
      wire::require_string(wire::required(error, "message", "error"), "message")
          .find("input-bound projection") != std::string::npos);
  CHECK(wire::is_null(wire::required(root, "capabilities", "report")));
}
} // namespace
