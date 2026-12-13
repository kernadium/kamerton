#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/runner/ordinary_session.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "runner/shared_ordinary_session_test_support.hpp"

namespace {
namespace session = kamerton::runner::ordinary_session;
namespace json = kamerton::contracts::protocol::detail;
using MemoryChannel =
    kamerton::test::ordinary_session_support::MemorySessionChannel;

[[nodiscard]] std::span<const std::byte> bytes(std::string_view text) {
  return kamerton::test::ordinary_session_support::bytes_of(text);
}

[[nodiscard]] MemoryChannel opening(std::uint32_t maximum = 2U) {
  MemoryChannel channel;
  channel.control("{\"kind\":\"open\",\"request\":{},\"sequence\":0,"
                  "\"session_id\":\"0123456789abcdef0123456789abcdef\","
                  "\"session_work_limit\":" +
                  std::to_string(maximum) + "}");
  return channel;
}

struct StubOwner final {
  std::uint64_t completed = 0U;
  std::uint64_t calls = 0U;
  bool published = false;

  [[nodiscard]] session::Callbacks callbacks(bool allows_early_finish = false) {
    return {.prepare =
                [allows_early_finish](const session::Open &open) {
                  if (!std::ranges::equal(open.request_bytes, bytes("{}"))) {
                    throw std::logic_error(
                        "exact embedded request was not retained");
                  }
                  return session::PreparedIdentity{
                      .initial_request_sha256 = std::string(64U, 'a'),
                      .source_binding = {.storage = json::JsonObject{}},
                      .allows_early_finish = allows_early_finish};
                },
            .run =
                [this](std::uint32_t count) {
                  ++calls;
                  completed += count;
                  return completed;
                },
            .finish =
                [this] {
                  published = true;
                  return json::parse_protocol_json(
                      bytes("{\"path\":\"report.json\"}"));
                }};
  }
};

[[nodiscard]] std::vector<json::JsonValue> responses(MemoryChannel &channel) {
  MemoryChannel retained;
  retained.input = channel.output;
  std::vector<json::JsonValue> result;
  while (retained.position != retained.input.size()) {
    result.push_back(json::parse_protocol_json(session::read_frame(retained)));
  }
  return result;
}

[[nodiscard]] std::string kind(const json::JsonValue &value) {
  return json::require_string(
      json::required(json::require_object(value, "response"), "kind",
                     "response"),
      "kind");
}

[[nodiscard]] std::uint8_t serve_error(MemoryChannel &channel,
                                       const session::Callbacks &callbacks) {
  try {
    session::serve(channel, callbacks);
  } catch (const session::SessionError &error) {
    return error.exit_code();
  }
  return 0U;
}
} // namespace

TEST_CASE("Should keep default session commands inert when wire sequence is "
          "invalid") {
  // Given: default construction has explicit values, not indeterminate fields.
  const session::Command command;
  CHECK(command.kind == session::CommandKind::empty);
  CHECK(command.sequence == 0U);
  CHECK(command.work_count == 0U);
  // When: the wire parser evaluates a command with sequence zero.
  // Then: those defaults do not admit a sequence-zero wire command.
  CHECK_THROWS_AS(static_cast<void>(session::parse_command(
                      bytes("{\"kind\":\"empty\",\"sequence\":0}"))),
                  session::SessionError);
}

TEST_CASE("Should acknowledge only actual completed work when a family session "
          "runs ordinary owner callbacks") {
  // Given: one prepared owner and two work chunks separated by EMPTY.
  auto channel = opening();
  channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":1}");
  channel.control("{\"kind\":\"empty\",\"sequence\":2}");
  channel.control("{\"kind\":\"run\",\"sequence\":3,\"work_count\":1}");
  channel.control("{\"kind\":\"finish\",\"sequence\":4}");
  StubOwner owner;
  // When: the one family loop serves the complete controller transcript.
  session::serve(channel, owner.callbacks());
  // Then: EMPTY did no work, both chunks executed and FINISH published once.
  CHECK(owner.completed == 2U);
  CHECK(owner.calls == 2U);
  CHECK(owner.published);
  const auto observed = responses(channel);
  REQUIRE(observed.size() == 5U);
  const std::array expected{"ready", "completed", "empty", "completed",
                            "finished"};
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CAPTURE(index);
    CHECK(kind(observed[index]) == expected[index]);
  }
}

TEST_CASE(
    "Should withhold completed ACK when the engine owner reports short work") {
  // Given: an admitted RUN whose engine callback completes one fewer step.
  auto channel = opening();
  channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":2}");
  StubOwner owner;
  auto callbacks = owner.callbacks();
  callbacks.run = [](std::uint32_t count) { return count - 1U; };
  // When: the family compares the actual completion witness with the prefix.
  const auto exit_code = serve_error(channel, callbacks);
  // Then: the I/O-integrity failure leaves READY as the only response.
  CHECK(exit_code == 4U);
  CHECK_FALSE(owner.published);
  const auto observed = responses(channel);
  REQUIRE(observed.size() == 1U);
  CHECK(kind(observed.front()) == "ready");
}

TEST_CASE("Should finish only the actual positive forward prefix when maximum "
          "OPEN is configured") {
  // Given: the safety maximum is an allowance, not work or storage to
  // materialize.
  auto channel = opening(2147483647U);
  channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":1}");
  channel.control("{\"kind\":\"finish\",\"sequence\":2}");
  StubOwner owner;
  // When: the engine admits forward-only early completion and executes one RUN.
  session::serve(channel, owner.callbacks(true));
  // Then: publication/FINISHED describe exactly one completed forward, not
  // maximum.
  CHECK(owner.calls == 1U);
  CHECK(owner.completed == 1U);
  CHECK(owner.published);
  CHECK(channel.output.size() < 4096U);
  const auto observed = responses(channel);
  REQUIRE(observed.size() == 3U);
  CHECK(session::detail::integer(
            std::get<json::JsonObject>(observed.front().storage),
            "session_work_limit") == 2147483647U);
  CHECK(kind(observed.back()) == "finished");
  CHECK(session::detail::integer(
            std::get<json::JsonObject>(observed.back().storage),
            "completed_total_work") == 1U);
}

TEST_CASE("Should retain exact training completion when a forward prefix could "
          "finish") {
  // Given: an opening session channel with one RUN and a FINISH command.
  auto channel = opening();
  channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":1}");
  channel.control("{\"kind\":\"finish\",\"sequence\":2}");
  StubOwner owner;
  // When: the session serves callbacks requiring training completion.
  const auto exit_code = serve_error(channel, owner.callbacks());
  // Then: the session refuses early finish while retaining exact completed
  // count.
  CHECK(exit_code == 2U);
  CHECK(owner.completed == 1U);
  CHECK_FALSE(owner.published);
  CHECK(responses(channel).size() == 2U);
}

TEST_CASE("Should refuse OPEN above the session safety maximum when "
          "initializing session") {
  // Given: an opening channel configured above the safety maximum.
  auto channel = opening(2147483648U);
  StubOwner owner;
  // When: serving the session before preparation.
  const auto exit_code = serve_error(channel, owner.callbacks(true));
  // Then: the session refuses without calling the owner or emitting responses.
  CHECK(exit_code == 2U);
  CHECK(channel.output.empty());
  CHECK(owner.calls == 0U);
  CHECK_FALSE(owner.published);
}

TEST_CASE("Should withhold FINISH when a forward RUN fails or overruns its "
          "remainder") {
  // Given: session channel transcripts with failing or overrun work counts.
  for (const bool fail_run : {false, true}) {
    CAPTURE(fail_run);
    auto channel = opening();
    channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":1}");
    if (!fail_run) {
      channel.control("{\"kind\":\"run\",\"sequence\":2,\"work_count\":2}");
    }
    channel.control(fail_run ? "{\"kind\":\"finish\",\"sequence\":2}"
                             : "{\"kind\":\"finish\",\"sequence\":3}");
    StubOwner owner;
    auto callbacks = owner.callbacks(true);
    if (fail_run) {
      callbacks.run = [](std::uint32_t) -> std::uint64_t {
        throw session::SessionError(4U, "unfinished engine RUN");
      };
    }
    // When: the session serves the failing or overrunning sequence.
    const auto exit_code = serve_error(channel, callbacks);
    // Then: FINISH is withheld and the session exits with an error.
    CHECK(exit_code == (fail_run ? 4U : 2U));
    CHECK_FALSE(owner.published);
    const auto observed = responses(channel);
    REQUIRE(observed.size() == (fail_run ? 1U : 2U));
    CHECK(kind(observed.back()) != "finished");
  }
}

TEST_CASE(
    "Should refuse control without more work when its order or bounds differ") {
  // Given: each adjacent invalid control follows the same authenticated OPEN.
  const std::array controls{
      "{\"kind\":\"run\",\"sequence\":2,\"work_count\":1}",
      "{\"kind\":\"run\",\"sequence\":1,\"work_count\":3}",
      "{\"kind\":\"run\",\"sequence\":1,\"work_count\":0}",
      "{\"kind\":\"finish\",\"sequence\":1}",
      "{\"extra\":0,\"kind\":\"empty\",\"sequence\":1}"};
  for (const auto *control : controls) {
    CAPTURE(control);
    for (const bool forward : {false, true}) {
      CAPTURE(forward);
      auto channel = opening();
      channel.control(control);
      StubOwner owner;
      // When: the shared state machine admits the next control.
      const auto exit_code = serve_error(channel, owner.callbacks(forward));
      // Then: every refusal is usage and no numerical callback ran.
      CHECK(exit_code == 2U);
      CHECK(owner.calls == 0U);
      CHECK_FALSE(owner.published);
    }
  }
}

TEST_CASE(
    "Should reject trailing input when FINISH precedes controller half-close") {
  // Given: either a complete allowance or eligible positive forward prefix.
  for (const auto count : {1U, 2U}) {
    CAPTURE(count);
    auto channel = opening();
    channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":" +
                    std::to_string(count) + "}");
    channel.control("{\"kind\":\"finish\",\"sequence\":2}");
    channel.input.push_back(std::byte{1U});
    StubOwner owner;
    // When: FINISH checks EOF before invoking ordinary final publication.
    const auto exit_code = serve_error(channel, owner.callbacks(true));
    // Then: the live prefix is never published as a successful terminal result.
    CHECK(exit_code == 2U);
    CHECK(owner.completed == count);
    CHECK_FALSE(owner.published);
  }
}

TEST_CASE(
    "Should preserve committed report when the final framed response fails") {
  // Given: complete work and a publisher that succeeds before transport fails.
  auto channel = opening();
  channel.control("{\"kind\":\"run\",\"sequence\":1,\"work_count\":2}");
  channel.control("{\"kind\":\"finish\",\"sequence\":2}");
  StubOwner owner;
  auto callbacks = owner.callbacks();
  callbacks.finish = [&] {
    owner.published = true;
    channel.refuse_writes = true;
    return json::parse_protocol_json(bytes("{\"path\":\"report.json\"}"));
  };
  // When: the already-committed report's FINISHED response cannot be written.
  try {
    session::serve(channel, callbacks);
    FAIL("final response failure must propagate");
  } catch (const session::SessionError &error) {
    // Then: callers receive explicit custody so they cannot replace the report.
    CHECK(error.exit_code() == 4U);
    CHECK(error.report_committed());
    CHECK(owner.published);
  }
}

TEST_CASE("Should refuse framed bytes when the length is empty oversized or "
          "truncated") {
  // Given: adjacent framing failures, before any OPEN admission.
  const std::array<std::vector<std::byte>, 3U> invalid{
      std::vector<std::byte>(4U),
      std::vector<std::byte>{std::byte{1U}, std::byte{0U}, std::byte{0U},
                             std::byte{1U}},
      std::vector<std::byte>{std::byte{0U}, std::byte{0U}, std::byte{0U},
                             std::byte{1U}}};
  for (std::size_t index = 0U; index < invalid.size(); ++index) {
    CAPTURE(index);
    MemoryChannel channel;
    channel.input = invalid[index];
    StubOwner owner;
    // When: the one family frame reader attempts OPEN.
    const auto exit_code = serve_error(channel, owner.callbacks());
    // Then: no readiness, work or publication is fabricated.
    CHECK(exit_code == 4U);
    CHECK(channel.output.empty());
    CHECK(owner.calls == 0U);
    CHECK_FALSE(owner.published);
  }
}

TEST_CASE("Should retire forward sequence owner once publication starts when "
          "publish_final_output throws") {
  // Given: a minimal PreparedForwardSequenceOwner whose publisher throws after
  // passing the retryable premature-FINISH preconditions.
  class ThrowingForwardSequenceOwner final
      : public kamerton::runner::PreparedForwardSequenceOwner<
            int, std::uint64_t, kamerton::runner::RunnerError,
            kamerton::runner::RunnerErrorCode::invalid_operation_shape> {
  public:
    explicit ThrowingForwardSequenceOwner(std::uint32_t limit) noexcept
        : PreparedForwardSequenceOwner(limit) {}

    std::uint64_t step_calls = 0U;
    std::uint64_t publish_calls = 0U;

  protected:
    [[nodiscard]] std::uint64_t run_step(std::uint64_t step_index) override {
      ++step_calls;
      return step_index + 1U;
    }

    [[nodiscard]] int publish_final_output(const std::uint64_t &) override {
      ++publish_calls;
      throw std::runtime_error("simulated output encoding failure");
    }
  };

  // Prefix session path: premature FINISH stays retryable, then a throwing
  // publish_final_output retires the owner so later RUN and FINISH fail.
  ThrowingForwardSequenceOwner prefix_owner(3U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(prefix_owner.finish_completed_prefix()),
      "forward sequence publication requires its complete live prefix",
      kamerton::runner::RunnerError);
  CHECK(prefix_owner.publish_calls == 0U);
  prefix_owner.run(1U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(prefix_owner.finish()),
      "forward sequence publication requires its complete live prefix",
      kamerton::runner::RunnerError);
  CHECK(prefix_owner.publish_calls == 0U);

  // When: prefix publication passes preconditions and the publisher throws.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(prefix_owner.finish_completed_prefix()),
      "simulated output encoding failure", std::runtime_error);
  // Then: the publisher ran once and subsequent RUN/FINISH calls are refused.
  CHECK(prefix_owner.publish_calls == 1U);
  CHECK(prefix_owner.step_calls == 1U);
  CHECK_THROWS_WITH_AS(
      prefix_owner.run(1U),
      "forward sequence requires a live nonempty remaining prefix",
      kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(prefix_owner.finish_completed_prefix()),
      "forward sequence publication requires its complete live prefix",
      kamerton::runner::RunnerError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(prefix_owner.finish()),
      "forward sequence publication requires its complete live prefix",
      kamerton::runner::RunnerError);
  CHECK(prefix_owner.publish_calls == 1U);
  CHECK(prefix_owner.step_calls == 1U);

  // Full-sequence finish() path also retires when publish_final_output throws.
  ThrowingForwardSequenceOwner full_owner(2U);
  full_owner.run(2U);
  CHECK_THROWS_WITH_AS(static_cast<void>(full_owner.finish()),
                       "simulated output encoding failure", std::runtime_error);
  CHECK(full_owner.publish_calls == 1U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(full_owner.finish()),
      "forward sequence publication requires its complete live prefix",
      kamerton::runner::RunnerError);
  CHECK(full_owner.publish_calls == 1U);
}
