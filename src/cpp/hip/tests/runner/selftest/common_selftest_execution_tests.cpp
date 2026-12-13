#include "doctest/doctest.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <variant>
#include <vector>

#include "../../../../test/common_selftest_test_support.hpp"
#include "../../../../test/current_configuration_test_support.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/selftest/common_selftest_execution.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"

namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace cryptography = kamerton::cryptography;

TEST_CASE("Should preserve configuration fields when private input binding "
          "replaces only the selected execution") {
  // Given: existing synthetic model/optimizer/workload values and both routes.
  namespace support = kamerton::configuration::test_support;
  const auto source = support::bytes(support::training_text);
  const auto original = support::admit(support::training_text);
  const auto routes = detail::declared_execution_routes();
  REQUIRE(routes.size() == 1U);
  // When: the shared contract owner binds each engine-selected execution tuple.
  for (const auto &execution : routes) {
    const auto admitted =
        kamerton::contracts::protocol::bind_selftest_configuration(source,
                                                                   execution);
    REQUIRE(admitted.has_value());
    const auto selected = detail::parse_requested_execution(execution);
    CAPTURE(selected.target().configuration_id);
    // Then: non-route values survive, and only the supplied route is adopted.
    CHECK(admitted->model_configuration().block_count() ==
          original.model_configuration().block_count());
    REQUIRE(admitted->optimizer_configuration().has_value());
    CHECK(admitted->optimizer_configuration()->learning_rate() ==
          original.optimizer_configuration()->learning_rate());
    REQUIRE(admitted->workload_configuration().has_value());
    CHECK(admitted->workload_configuration()->batch_size() ==
          original.workload_configuration()->batch_size());
    CHECK(admitted->execution_configuration().target().configuration_id ==
          selected.target().configuration_id);
  }
}

TEST_CASE("Should preserve missing-field precedence when private "
          "configuration binding receives an invalid execution") {
  // Given: an absent member and an invalid execution, without any engine call.
  namespace support = kamerton::configuration::test_support;
  namespace protocol = kamerton::contracts::protocol;
  const auto missing_bytes = support::bytes("{}");
  const detail::JsonValue invalid_execution{.storage = nullptr};
  const kamerton::artifacts::ArtifactPayload source{
      protocol::ArtifactReference{"configuration", "kamerton:configuration:1.0",
                                  "application/json", "configuration.json",
                                  std::to_string(missing_bytes.size()),
                                  cryptography::sha256_hex(missing_bytes)},
      std::vector<std::byte>(missing_bytes.begin(), missing_bytes.end())};
  // When: the shared binder and existing engine wrapper inspect the same input.
  // Then: only a missing member returns absence; the owner retains its error.
  CHECK_FALSE(
      protocol::bind_selftest_configuration(missing_bytes, invalid_execution)
          .has_value());
  CHECK_THROWS_WITH_AS(static_cast<void>(detail::admit_selftest_configuration(
                           source, invalid_execution)),
                       "initialization fixture configuration has no execution",
                       runner::RunnerError);
  CHECK_THROWS_AS(
      static_cast<void>(protocol::bind_selftest_configuration(
          support::bytes(support::training_text), invalid_execution)),
      protocol::ProtocolError);
  CHECK_THROWS_AS(static_cast<void>(protocol::bind_selftest_configuration(
                      support::bytes("["), invalid_execution)),
                  protocol::ProtocolError);
}

TEST_CASE("Should execute retained common answers when native production "
          "primitives own the private selftest") {
  // Given: the independently selected shared inputs and expected payloads.
  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(
          KAMERTON_RUNNER_REPOSITORY);
  REQUIRE(fixtures.size() == 4U);
  for (const auto &route : detail::declared_execution_routes()) {
    const auto execution = detail::parse_requested_execution(route);
    CAPTURE(execution.target().configuration_id);
    for (const auto &fixture : fixtures) {
      CAPTURE(fixture.input.reference().name());
      // When: the actual engine-private executor runs without expected bytes.
      const auto observed = detail::execute_common_selftest(
          fixture.input.bytes(), fixture.input.reference(),
          fixture.dependencies, route);
      // Then: all four rows reproduce the retained raw answers exactly.
      CHECK(observed == fixture.expected);
      CHECK(detail::execute_common_selftest(
                fixture.input.bytes(), fixture.input.reference(),
                fixture.dependencies, route) == fixture.expected);
    }
  }
}

TEST_CASE("Should retain finite-value refusal when raw conversion "
          "observations include overflow") {
  // Given: retained scalar KAT finite-overflow midpoint inputs.
  constexpr std::uint64_t fp32_overflow = 0x47effffff0000000U;
  constexpr std::uint64_t bf16_overflow = 0x47eff00000000000U;
  // When: the production primitive returns raw IEEE observations.
  CHECK(kamerton::dtypes::round_scalar_bits(
            fp32_overflow, kamerton::dtypes::Binary32Bits{}) == 0x7f800000U);
  CHECK(kamerton::dtypes::round_scalar_bits(
            bf16_overflow, kamerton::dtypes::BFloat16Bits{}) == 0x7f80U);
  // Then: ordinary shared scalar conversion admission still refuses them.
  CHECK_THROWS_AS(static_cast<void>(kamerton::dtypes::convert_scalar(
                      fp32_overflow, kamerton::dtypes::Binary32Bits{})),
                  kamerton::dtypes::NonFiniteError);
  CHECK_THROWS_AS(static_cast<void>(kamerton::dtypes::convert_scalar(
                      bf16_overflow, kamerton::dtypes::BFloat16Bits{})),
                  kamerton::dtypes::NonFiniteError);
}

TEST_CASE("Should refuse changed common inputs when private execution "
          "retains independently selected identities") {
  // Given: the four designated fixture identities and private GPU route.
  namespace protocol = kamerton::contracts::protocol;
  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(
          KAMERTON_RUNNER_REPOSITORY);
  const auto route = detail::declared_execution_routes().front();
  const auto foreign = kamerton::test::with_replaced_string_field(
      route, "device_id", "foreign_device");
  for (const auto &fixture : fixtures) {
    CAPTURE(fixture.input.reference().name());
    const auto changed =
        kamerton::common_selftest_test_support::with_trailing_space(
            fixture.input.bytes());
    // When: bytes no longer match the selected source object.
    // Then: the executor refuses before mathematical work.
    CHECK_THROWS_AS(
        static_cast<void>(detail::execute_common_selftest(
            changed, fixture.input.reference(), fixture.dependencies, route)),
        protocol::ProtocolError);
    CHECK_THROWS_AS(static_cast<void>(detail::execute_common_selftest(
                        fixture.input.bytes(), fixture.input.reference(),
                        fixture.dependencies, foreign)),
                    runner::RunnerError);
    if (fixture.input.reference().name() == "initialization_kat") {
      // The seed/configuration join is required independently of the fixture.
      CHECK_THROWS_AS(
          static_cast<void>(detail::execute_common_selftest(
              fixture.input.bytes(), fixture.input.reference(), {}, route)),
          runner::RunnerError);
    }
  }
}

TEST_CASE("Should ignore embedded answers when private value-only execution "
          "consumes only authenticated source words") {
  // Given: an in-memory parser control, not changed shipped fixture bytes.
  namespace protocol = kamerton::contracts::protocol;
  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(
          KAMERTON_RUNNER_REPOSITORY);
  const auto &fixture = fixtures.front();
  auto document = detail::parse_protocol_json(fixture.input.bytes());
  auto &routes = kamerton::test::mutable_field(document, "routes");
  for (auto &route : std::get<detail::JsonObject>(routes.storage).values) {
    for (auto &value : kamerton::test::mutable_array_field(route, "vectors")) {
      kamerton::test::mutable_field(value, "expected_destination_bits") = {
          .storage = std::string("0")};
    }
  }
  const auto changed = detail::canonicalize_protocol_json(document);
  const auto &source = fixture.input.reference();
  const protocol::ArtifactReference control(
      source.name(), source.contract_id(), source.media_type(), source.path(),
      std::to_string(changed.size()), cryptography::sha256_hex(changed));
  // When: the private executor is given equivalent authenticated input words.
  const auto observed = detail::execute_common_selftest(
      changed, control, {}, detail::declared_execution_routes().front());
  // Then: embedded declarations cannot substitute for the actual answer.
  CHECK(observed == fixture.expected);
}
