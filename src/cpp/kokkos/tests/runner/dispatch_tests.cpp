// source-exception: rules=SOURCE_MODULE_SIZE; reason=One dispatch; owner=Kokkos
// One dispatch contract fixture joins authenticated private roster and retained
// answers with typed snapshot codecs, authority refusals and resident-source
// checks. Splitting this fixture would duplicate its shared setup or separate
// coupled authority and exact-store assertions.
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "../../../test/common_selftest_test_support.hpp"
#include "../../../test/graph_selftest_test_support.hpp"
#include "../../../test/optimizer_selftest_test_support.hpp"
#include "../../../test/process_test_support.hpp"
#include "../../source/optimizer/device_program/hybrid_q8.hpp"
#include "../../source/optimizer/persistence/persistence_internal.hpp"
#include "../../source/runner/selftest/common_selftest_execution.hpp"
#include "../../source/runner/selftest/graph_selftest_execution.hpp"
#include "../../source/runner/selftest/optimizer_selftest_execution.hpp"
#include "../../source/runner/training/training_residency.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace runner = kamerton::kokkos::runner;

TEST_CASE("Should retain every closed runner error identity when contract "
          "values are shared") {
  // Given: the original engine enum-to-wire identities, independent of the
  // table.
  // When: each engine error and out-of-registry ordinal cross the error
  // boundary.
  // Then: enum ordinals, exact wire identities, and out-of-registry refusal are
  // retained.
  CHECK_NOTHROW((kamerton::test::verify_closed_runner_error_identities<
                 runner::RunnerErrorCode, runner::RunnerError>(
      [](runner::RunnerErrorCode code) { return runner::identifier(code); })));
}

namespace {
// Stack-only views instantiate the actual portable production functor. They
// neither initialize Kokkos nor evaluate an alternate optimizer formula.
template <typename Value, std::size_t Extent> struct StackView final {
  Kokkos::Array<Value, Extent> *values;

  KOKKOS_INLINE_FUNCTION
  Value &operator()(std::uint64_t index) const noexcept {
    return (*values)[index];
  }
};

struct StackStatus final {
  std::uint32_t *bits;

  KOKKOS_INLINE_FUNCTION
  std::uint32_t &operator()() const noexcept { return *bits; }
};

std::array<wire::JsonValue, 2U> proposed_executions() {
  const auto bytes = kamerton::artifacts::read_bounded_file(
      KAMERTON_KOKKOS_PROPOSAL_RESOURCE_PATH, 65536U);
  const auto document = wire::parse_protocol_json(bytes);
  const auto &packet = wire::require_object(document, "proposal");
  const auto &additional = wire::require_array(
      wire::required(packet, "additional_requested_execution_proposals",
                     "proposal"),
      "additional proposals");
  const auto &bf16 = wire::require_object(additional.at(0U), "BF16 proposal");
  return {wire::required(packet, "requested_execution", "proposal"),
          wire::required(bf16, "requested_execution", "BF16 proposal")};
}

protocol::RunnerRequest request(wire::JsonValue execution) {
  constexpr std::string_view envelope =
      R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"dtype_route_control","verb":"forward","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]})";
  auto document = wire::parse_protocol_json(
      std::as_bytes(std::span(envelope.data(), envelope.size())));
  auto &object = std::get<wire::JsonObject>(document.storage);
  const auto found = std::ranges::find(object.names, "requested_execution");
  object.values[static_cast<std::size_t>(found - object.names.begin())] =
      std::move(execution);
  return protocol::parse_request(wire::canonicalize_protocol_json(document));
}
} // namespace

TEST_CASE("Should preserve exact scalar operands when named Kokkos update "
          "inputs enter the production transition") {
  namespace program = kamerton::kokkos::optimizer::device_program;
  // Given: power-of-two operands whose exact transition is first=.75,
  // second=1, direction=.75, and the optional decayed parameter=1.
  std::uint32_t status = 0U;
  program::ElementUpdateRequest request{
      .parameter = 2.0F,
      .gradient = 1.0F,
      .first_moment = 0.5F,
      .second_moment = 1.0F,
      .next_first_product = 0.5F,
      .next_second_product = 0.0F,
      .beta_one = 0.5F,
      .beta_two = 0.5F,
      .one_minus_beta_one = 0.5F,
      .one_minus_beta_two = 0.5F,
      .learning_rate = 0.25F,
      .epsilon = 1.0F,
      .decay_multiplier = 0.5F,
      .apply_weight_decay = true,
  };
  // When: the production scalar transition receives each explicit decay mode.
  const auto decayed = program::update_element(request, StackStatus{&status});
  request.apply_weight_decay = false;
  const auto unchanged = program::update_element(request, StackStatus{&status});
  // Then: exact binary32 results and refusal bits preserve every operand role.
  CHECK(std::bit_cast<std::uint32_t>(decayed.parameter) == 0x3f50'0000U);
  CHECK(std::bit_cast<std::uint32_t>(unchanged.parameter) == 0x3fe8'0000U);
  CHECK(std::bit_cast<std::uint32_t>(decayed.first_moment) == 0x3f40'0000U);
  CHECK(std::bit_cast<std::uint32_t>(decayed.second_moment) == 0x3f80'0000U);
  CHECK(status == 0U);
  // Given: a unit product makes the bias-correction denominator zero.
  request.next_first_product = 1.0F;
  // When: the same transition runs with the invalid correction.
  static_cast<void>(program::update_element(request, StackStatus{&status}));
  // Then: its existing nonfinite/invalid-candidate bit remains observable.
  CHECK(status == 4U);
}

TEST_CASE("Should preserve partial and frozen q8 elements when both production "
          "block passes run with stack-owned host views") {
  namespace program = kamerton::kokkos::optimizer::device_program;
  // Given: one two-element partial block with one active and one frozen cohort;
  // exact zero moments, unit gradient, and power-of-two optimizer scalars.
  Kokkos::Array<float, 2U> parameters{2.0F, 3.0F};
  Kokkos::Array<float, 2U> gradients{1.0F, 1.0F};
  Kokkos::Array<std::uint8_t, 2U> first_codes{127U, 127U};
  Kokkos::Array<std::uint8_t, 2U> second_codes{0U, 0U};
  Kokkos::Array<float, 1U> first_scales{0.0F};
  Kokkos::Array<float, 1U> second_scales{0.0F};
  Kokkos::Array<float, 2U> next_parameters{};
  Kokkos::Array<std::uint8_t, 2U> next_first_codes{};
  Kokkos::Array<std::uint8_t, 2U> next_second_codes{};
  Kokkos::Array<float, 1U> next_first_scales{};
  Kokkos::Array<float, 1U> next_second_scales{};
  Kokkos::Array<float, 2U> first_products{0.0F, 1.0F};
  Kokkos::Array<float, 2U> second_products{0.0F, 1.0F};
  Kokkos::Array<std::uint8_t, 2U> frozen{0U, 1U};
  std::uint32_t status = 0U;
  const program::UpdateHybridQ8Block operation{
      .old_parameter = StackView{&parameters},
      .gradient = StackView{&gradients},
      .old_first_code = StackView{&first_codes},
      .old_first_scale = StackView{&first_scales},
      .old_second_code = StackView{&second_codes},
      .old_second_scale = StackView{&second_scales},
      .next_parameter = StackView{&next_parameters},
      .next_first_code = StackView{&next_first_codes},
      .next_first_scale = StackView{&next_first_scales},
      .next_second_code = StackView{&next_second_codes},
      .next_second_scale = StackView{&next_second_scales},
      .next_first_products = StackView{&first_products},
      .next_second_products = StackView{&second_products},
      .frozen = StackView{&frozen},
      .status = StackStatus{&status},
      .cohort_layout = {.base = 0U, .divisor = 1U, .kind = 0U},
      .element_count = 2U,
      .beta_one = 0.0F,
      .beta_two = 0.0F,
      .one_minus_beta_one = 1.0F,
      .one_minus_beta_two = 1.0F,
      .learning_rate = 0.25F,
      .epsilon = 1.0F,
      .decay_multiplier = 0.5F,
      .apply_weight_decay = true,
  };
  // When: the production validation/update pass and re-encoding pass execute.
  operation(0U);
  // Then: active parameter=.875, frozen parameter=3; unit active moments and
  // logical-zero frozen moments share unit scales and canonical codes; unsigned
  // code 0 then reads back as the positive minimum, not arithmetic zero.
  CHECK(status == 0U);
  CHECK(std::bit_cast<std::uint32_t>(next_parameters[0U]) == 0x3f60'0000U);
  CHECK(std::bit_cast<std::uint32_t>(next_parameters[1U]) == 0x4040'0000U);
  CHECK(next_first_codes[0U] == 255U);
  CHECK(next_first_codes[1U] == 127U);
  CHECK(next_second_codes[0U] == 255U);
  CHECK(next_second_codes[1U] == 0U);
  CHECK(std::bit_cast<std::uint32_t>(next_first_scales[0U]) == 0x3f80'0000U);
  CHECK(std::bit_cast<std::uint32_t>(next_second_scales[0U]) == 0x3f80'0000U);
  // Given: the first-moment block uses 128 instead of 127 for zero.
  first_codes[1U] = 128U;
  // When: the same production block routine validates that input.
  operation(0U);
  // Then: the existing noncanonical-input refusal bit is retained.
  CHECK(status == 2U);
}

TEST_CASE("Should preserve checkpoint record spellings when typed moment "
          "roles select names without string argument interchange") {
  namespace optimizer = kamerton::kokkos::optimizer;
  // Given: one canonical parameter name and the two admitted moment roles.
  // When: the production naming helper constructs fp32 and q8 record names.
  // Then: the existing artifact names remain byte-for-byte unchanged.
  CHECK(optimizer::moment_name("parameter",
                               optimizer::OptimizerMomentKind::first) ==
        "parameter.first_moment");
  CHECK(optimizer::moment_name("parameter",
                               optimizer::OptimizerMomentKind::second) ==
        "parameter.second_moment");
  CHECK(optimizer::q8_moment_name("parameter",
                                  optimizer::OptimizerMomentKind::first,
                                  optimizer::Q8MomentComponent::code) ==
        "parameter.first_moment.moment_code");
  CHECK(optimizer::q8_moment_name("parameter",
                                  optimizer::OptimizerMomentKind::second,
                                  optimizer::Q8MomentComponent::scale) ==
        "parameter.second_moment.moment_scale");
}

TEST_CASE("Should bind a complete private roster when Kokkos supplies only its "
          "two inactive source proposals") {
  // Given: the independently retained generation-time inventory used by these
  // private executors, not an identity derived from an observed engine answer.
  const auto inventory =
      kamerton::common_selftest_test_support::inventory_bytes(".");
  const auto selected =
      kamerton::artifacts::selftest_inventory_reference(inventory);
  // When: the engine-owned consumer supplies its exact two proposal routes to
  // the existing family representation. Retain actual bytes before assertions.
  const auto roster =
      runner::detail::private_declared_selftest_roster(inventory, selected);
  const auto directory =
      kamerton::test::process::case_directory("private-kokkos-declared-roster");
  kamerton::test::process::write_fixture(directory / "roster.json", roster);
  const auto document = wire::parse_protocol_json(roster);
  const auto &rows = wire::require_array(document, "private roster");
  // Then: four common rows and two rows per proposal preserve exact complete
  // identities; repeated consumption is byte-identical, not a runtime vote.
  REQUIRE(rows.size() == 8U);
  CHECK(wire::canonicalize_protocol_json(document) == roster);
  CHECK(runner::detail::private_declared_selftest_roster(inventory, selected) ==
        roster);
  std::array<std::uint32_t, 2U> route_rows{};
  const auto executions = proposed_executions();
  for (const auto &row : rows) {
    const auto &comparison = wire::require_object(
        wire::required(wire::require_object(row, "row"), "comparison", "row"),
        "comparison");
    if (std::ranges::find(comparison.names, "admitted_route") ==
        comparison.names.end()) {
      continue;
    }
    const auto route_bytes = wire::canonicalize_protocol_json(
        wire::required(comparison, "admitted_route", "comparison"));
    for (std::size_t index = 0U; index < executions.size(); ++index) {
      if (route_bytes == wire::canonicalize_protocol_json(executions[index])) {
        ++route_rows[index];
      }
    }
  }
  CHECK(route_rows[0U] == 2U);
  CHECK(route_rows[1U] == 2U);
  CHECK(runner::detail::private_authenticated_selftest_roster_sha256({
            .inventory = inventory,
            .roster = roster,
        }) == kamerton::cryptography::sha256_hex(roster));
  CHECK(runner::detail::private_build_selftest_roster_sha256() ==
        kamerton::cryptography::sha256_hex(roster));
  // Given: a substituted retained roster under the frozen build identity.
  auto changed_roster = roster;
  changed_roster.back() = std::byte{' '};
  // When: runner::detail::private_authenticated_selftest_roster_sha256
  // exercises the stated case inputs. Then: complete resource authentication
  // rejects the substitution.
  CHECK_THROWS_AS(
      static_cast<void>(
          runner::detail::private_authenticated_selftest_roster_sha256({
              .inventory = inventory,
              .roster = changed_roster,
          })),
      std::runtime_error);
  // Given: changed bytes under the same independently selected identity.
  auto substituted = inventory;
  substituted.back() = std::byte{' '};
  // When: runner::detail::private_declared_selftest_roster exercises the stated
  // case inputs. Then: engine artifact classification refuses the changed
  // declarations.
  CHECK_THROWS_AS(
      static_cast<void>(runner::detail::private_declared_selftest_roster(
          substituted, selected)),
      runner::RunnerError);
}

TEST_CASE("Should bind exact retained q8 words when the Kokkos production "
          "value accessor runs without device allocation") {
  namespace program = kamerton::kokkos::optimizer::device_program;
  // Given: active OPT-STATE-001 full table identities and scale-one
  // KATs.
  constexpr std::array digests{
      "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c",
      "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"};
  for (const std::uint8_t kind : {std::uint8_t{0U}, std::uint8_t{1U}}) {
    CAPTURE(kind);
    std::vector<std::byte> payload;
    // When: the very accessor used by the device program supplies all256 words.
    for (std::uint16_t code = 0U; code < 256U; ++code) {
      const auto bits = std::bit_cast<std::uint32_t>(
          program::q8_codebook_value(kind, static_cast<std::uint8_t>(code)));
      for (std::uint32_t byte = 0U; byte < 4U; ++byte) {
        payload.push_back(
            static_cast<std::byte>((bits >> (8U * byte)) & 0xffU));
      }
    }
    // Then: complete bits match the selected payload, not a rebuilt ideal
    // table.
    CHECK(kamerton::cryptography::sha256_hex(payload) == digests[kind]);
  }
  constexpr std::array<float, 12U> signed_values{
      -1.0F, -0.5F,   -0.1F, -0.01F, -0.0001F, -0.0F,
      0.0F,  0.0001F, 0.01F, 0.1F,   0.5F,     1.0F};
  constexpr std::array<std::uint8_t, 12U> signed_codes{
      0U, 35U, 64U, 96U, 120U, 127U, 127U, 134U, 158U, 190U, 219U, 255U};
  for (std::size_t index = 0U; index < signed_values.size(); ++index) {
    CAPTURE(index);
    CHECK(program::encode_q8_value(0U, signed_values[index], 1.0F) ==
          signed_codes[index]);
  }
  // Derived adjacent midpoints: exact halves of code128 and code126 magnitudes.
  CHECK(program::encode_q8_value(0U, std::bit_cast<float>(0x3493'a3b7U),
                                 1.0F) == 127U);
  CHECK(program::encode_q8_value(0U, std::bit_cast<float>(0xb493'a3b7U),
                                 1.0F) == 126U);
  constexpr std::array<float, 8U> unsigned_values{
      0.0F, 0.00000001F, 0.000001F, 0.0001F, 0.01F, 0.1F, 0.5F, 1.0F};
  constexpr std::array<std::uint8_t, 8U> unsigned_codes{0U,  0U,   2U,   14U,
                                                        62U, 126U, 183U, 255U};
  for (std::size_t index = 0U; index < unsigned_values.size(); ++index) {
    CAPTURE(index);
    CHECK(program::encode_q8_value(1U, unsigned_values[index], 1.0F) ==
          unsigned_codes[index]);
  }
}

TEST_CASE("Should use the positive codebook minimum and retain underflow when "
          "Kokkos q8 "
          "helpers run on HOST") {
  namespace program = kamerton::kokkos::optimizer::device_program;
  // Given: exact scale-one values on either side of the new 0/1 boundary.
  constexpr std::array<std::uint32_t, 4U> inputs{0U, 0x336c'3924U, 0x344c'02ceU,
                                                 0x344c'02cfU};
  constexpr std::array<std::uint8_t, 4U> codes{0U, 0U, 0U, 1U};
  // When: the production operation below consumes the stated input.
  // Then: the actual device-program accessor and nearest-code helper run
  // without allocation; code 0 is positive, not an arithmetic zero reference.
  CHECK(program::q8_codebook_word(1U, 0U) == 0x336c'3924U);
  for (std::size_t index = 0U; index < inputs.size(); ++index) {
    CHECK(program::encode_q8_value(1U, std::bit_cast<float>(inputs[index]),
                                   1.0F) == codes[index]);
  }
  // Given: the independently constructed input above.
  // When: smallest-normal scale multiplies the first two table entries.
  const float scale = std::bit_cast<float>(0x0080'0000U);
  const float minimum = scale * program::q8_codebook_value(1U, 0U);
  const float next = scale * program::q8_codebook_value(1U, 1U);
  // Then: decoded positivity is not promised, and no floor is introduced.
  CHECK(std::bit_cast<std::uint32_t>(minimum) == 0U);
  CHECK(std::bit_cast<std::uint32_t>(next) == 3U);
}

TEST_CASE("Should accept only canonical zero q8 blocks when Kokkos production "
          "checkpoint validation authenticates original bytes") {
  namespace optimizer = kamerton::kokkos::optimizer;
  // Given: exact positive-zero scales and the protected first/second zero
  // codes.
  const std::array<std::byte, 4U> scales{};
  for (const auto kind : {optimizer::OptimizerMomentKind::first,
                          optimizer::OptimizerMomentKind::second}) {
    CAPTURE(kind);
    std::array<std::byte, 256U> codes;
    codes.fill(kind == optimizer::OptimizerMomentKind::first ? std::byte{127U}
                                                             : std::byte{0U});
    // When: the actual checkpoint consumer validates a full block.
    // Then: a zero scale requires the canonical zero code for this moment.
    // A scale encoded as negative zero is also rejected.
    CHECK_NOTHROW(
        optimizer::require_valid_q8(codes, scales, kind, codes.size()));
    codes[0U] = kind == optimizer::OptimizerMomentKind::first ? std::byte{128U}
                                                              : std::byte{1U};
    CHECK_THROWS_AS(
        optimizer::require_valid_q8(codes, scales, kind, codes.size()),
        optimizer::OptimizerError);
    codes[0U] = kind == optimizer::OptimizerMomentKind::first ? std::byte{127U}
                                                              : std::byte{0U};
    auto negative_zero = scales;
    negative_zero[3U] = std::byte{128U};
    CHECK_THROWS_AS(
        optimizer::require_valid_q8(codes, negative_zero, kind, codes.size()),
        optimizer::OptimizerError);
  }
}

TEST_CASE("Should preserve original private configuration bytes when Kokkos "
          "binds an owned execution tuple") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(".");
  for (const auto &fixture : fixtures) {
    if (fixture.input.reference().name() != "initialization_kat") {
      continue;
    }
    const auto decoded = protocol::decode_common_selftest_input(
        fixture.input.bytes(), fixture.input.reference());
    const auto &inputs = std::get<protocol::InitializationInputs>(decoded);
    const auto source =
        std::ranges::find(fixture.dependencies, inputs.configuration,
                          &kamerton::artifacts::ArtifactPayload::reference);
    REQUIRE(source != fixture.dependencies.end());
    for (const auto &route : proposed_executions()) {
      const auto admitted =
          runner::detail::admit_selftest_configuration(*source, route);
      // The independent control uses value copy; production moves an owned
      // value cloned through the once-owned existing codec. All other source
      // configuration fields must remain byte-for-byte canonical equivalents.
      // When: wire::parse_protocol_json exercises the stated case inputs.
      auto expected = wire::parse_protocol_json(source->bytes());
      auto &object = std::get<wire::JsonObject>(expected.storage);
      const auto position =
          std::ranges::find(object.names, "execution_configuration");
      // Then: the checks verify preserve original private configuration bytes.
      REQUIRE(position != object.names.end());
      object.values[static_cast<std::size_t>(position - object.names.begin())] =
          route;
      CHECK(admitted.configuration_sha256() ==
            kamerton::cryptography::sha256_hex(
                wire::canonicalize_protocol_json(expected)));
    }
  }
}

TEST_CASE("Should refuse private Kokkos graph authority defects before any "
          "resident work starts when given original selected graph inputs and "
          "inactive engine-owned routes") {
  // Given: original selected graph inputs and inactive engine-owned routes.
  const auto fixtures =
      // When: kamerton::graph_selftest_test_support::retained_fixtures
      // exercises the stated case inputs.
      kamerton::graph_selftest_test_support::retained_fixtures(".");
  // Then: the checks verify refuse private Kokkos graph authority defects
  // before any resident work starts.
  kamerton::graph_selftest_test_support::check_dependency_authority_refusals<
      runner::RunnerError>(
      proposed_executions(), fixtures, wire::parse_requested_execution,
      protocol::decode_graph_selftest_template,
      runner::detail::execute_graph_selftest,
      [](auto &incomplete) { incomplete.back() = incomplete.front(); });
}

TEST_CASE("Should refuse private Kokkos optimizer authority defects before any "
          "resident work starts when graph fixture authority is altered before "
          "resident execution") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixtures =
      // When: kamerton::optimizer_selftest_test_support::retained_fixtures
      // exercises the stated case inputs.
      kamerton::optimizer_selftest_test_support::retained_fixtures(".");
  // Then: the checks verify refuse private Kokkos optimizer authority defects
  // before any resident work starts.
  kamerton::graph_selftest_test_support::check_dependency_authority_refusals<
      runner::RunnerError>(
      proposed_executions(), fixtures, wire::parse_requested_execution,
      protocol::decode_optimizer_selftest_template,
      runner::detail::execute_optimizer_selftest,
      [](auto &incomplete) { incomplete[1U] = incomplete.front(); });
}

TEST_CASE("Should execute retained common value answers when Kokkos "
          "production primitives own the private selftest") {
  // Given: selected shared inputs and independent expected byte payloads.
  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(".");
  REQUIRE(fixtures.size() == 4U);
  for (const auto &route : proposed_executions()) {
    for (const auto &fixture : fixtures) {
      if (fixture.input.reference().name() == "initialization_kat") {
        continue; // The actual resident initializer needs a physical slot.
      }
      CAPTURE(fixture.input.reference().name());
      // When: the private executor consumes inputs, never expected payloads.
      const auto observed = runner::detail::execute_common_selftest(
          fixture.input.bytes(), fixture.input.reference(), {}, route);
      // Then: each value row matches exactly without opening a GPU context.
      CHECK(observed == fixture.expected);
      const auto foreign = kamerton::test::with_replaced_string_field(
          route, "device_id", "foreign_device");
      CHECK_THROWS_AS(
          static_cast<void>(runner::detail::execute_common_selftest(
              fixture.input.bytes(), fixture.input.reference(), {}, foreign)),
          runner::RunnerError);
    }
  }
}

TEST_CASE(
    "Should route exact FP32 and BF16 proposals when dtype identities agree") {
  // Given: the exact centralized inactive proposal tuples, not installed
  // routes.
  const auto executions = proposed_executions();
  for (const auto &execution : executions) {
    const auto admitted = request(execution);
    CAPTURE(admitted.requested_execution().target().configuration_id);
    // When: private ordinary dispatch admits the complete execution identity.
    const auto route = runner::dispatch(admitted);
    // Then: both complete tuples reach the same dtype-typed graph branch.
    CHECK(route == runner::ProtocolCommand::forward);
  }
}

TEST_CASE("Should refuse unknown verbs when Kokkos dispatches an unregistered "
          "command") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const auto &execution : proposed_executions()) {
    for (const std::string_view unknown_verb :
         {"unknown_verb_a", "unknown-verb-b", "unknown_verb_c"}) {
      auto document =
          // When: wire::parse_protocol_json exercises the stated case inputs.
          wire::parse_protocol_json(request(execution).canonical_json());
      auto &object = std::get<wire::JsonObject>(document.storage);
      const auto found = std::ranges::find(object.names, "verb");
      object.values[static_cast<std::size_t>(found - object.names.begin())]
          .storage = std::string(unknown_verb);
      const auto unsupported =
          protocol::parse_request(wire::canonicalize_protocol_json(document));
      try {
        static_cast<void>(runner::dispatch(unsupported));
        FAIL("unknown verb was admitted");
      } catch (const runner::RunnerError &error) {
        // Then: unrecognized verb spellings must be refused.
        CHECK(error.code() == runner::RunnerErrorCode::unsupported_verb);
      }
    }
  }
}

TEST_CASE("Should stage resident source properties when exact Kokkos "
          "proposals remain inactive") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: proposed_executions exercises the stated case inputs.
  const auto proposals = proposed_executions();
  const auto rows = protocol::parse_training_state_residency(
      runner::detail::proposed_training_state_residency(), proposals);
  // Then: the checks verify stage resident source properties.
  REQUIRE(rows.size() == 2U);
  for (const auto &row : rows) {
    CHECK(row.status == protocol::TrainingStateResidencyStatus::implemented);
    CHECK(runner::dispatch(request(row.resolved_execution)) ==
          runner::ProtocolCommand::forward);
  }
}

TEST_CASE(
    "Should refuse crossed proposal identities when dtype fields disagree") {
  // Given: each complete proposal with only its compute dtype crossed.
  const auto originals = proposed_executions();
  auto executions = originals;
  for (std::size_t index = 0U; index < executions.size(); ++index) {
    auto &object = std::get<wire::JsonObject>(executions[index].storage);
    const auto &other =
        wire::require_object(originals[1U - index], "other route");
    const auto found = std::ranges::find(object.names, "compute_dtype");
    object.values[static_cast<std::size_t>(found - object.names.begin())] =
        wire::required(other, "compute_dtype", "other route");
    const auto crossed = request(executions[index]);
    CAPTURE(crossed.requested_execution().target().configuration_id);
    // When: dispatch sees a configuration/dtype identity not present in the
    // packet.
    try {
      static_cast<void>(runner::dispatch(crossed));
      FAIL("crossed dtype proposal was admitted");
    } catch (const runner::RunnerError &error) {
      // Then: host admission refuses before any runtime or numerical work.
      CHECK(error.code() == runner::RunnerErrorCode::invalid_execution);
    }
  }
}
