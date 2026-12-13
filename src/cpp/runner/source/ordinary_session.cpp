#include "kamerton/runner/ordinary_session.hpp"

#include <array>
#include <cstdlib>
#include <exception>
#include <optional>
#include <utility>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"

namespace kamerton::runner::ordinary_session {
namespace {
namespace json = contracts::protocol::detail;

[[nodiscard]] JsonValue number(std::uint64_t value) {
  return {
      .storage =
          json::JsonNumber{
              .lexeme = std::to_string(value),
              .value = static_cast<double>(value),
          },
  };
}

using contracts::protocol::json_fields::append;

[[nodiscard]] json::JsonObject
response(const Open &open, std::uint64_t sequence, std::string_view kind) {
  json::JsonObject object;
  append(object, "kind", {.storage = std::string(kind)});
  append(object, "sequence", number(sequence));
  append(object, "session_id", {.storage = open.session_id});
  return object;
}

/** Validate cyclic pair grammar BEFORE reading `train_sequence_control`, then
 * parse the control file once against K and OPEN.work_limit before
 * callbacks.prepare loads tensors, state, or runtimes. */
[[nodiscard]] TrainSchedule preflight_cyclic_train_schedule(
    const contracts::protocol::RunnerRequest &request,
    const std::filesystem::path &directory, std::uint32_t open_work_limit,
    const SessionProcessMessages &messages) {
  try {
    const auto admitted = admit_cyclic_train_schedule(
        request,
        [&](const contracts::protocol::ArtifactReference &control_ref) {
          return artifacts::ArtifactPayload(
              control_ref,
              artifacts::read_bounded_file(directory / control_ref.path(),
                                           maximum_frame_bytes));
        });
    if (admitted.step_limit() != open_work_limit) {
      throw SessionError(2U, messages.work_limit_mismatch);
    }
    return TrainSchedule::cyclic_session(admitted);
  } catch (const SessionError &) {
    throw;
  } catch (const RunnerError &error) {
    throw SessionError(2U, error.what());
  } catch (const contracts::protocol::ProtocolError &error) {
    throw SessionError(2U, error.what());
  } catch (const artifacts::ArtifactError &error) {
    throw SessionError(4U, error.what());
  }
}
} // namespace

// NOLINTNEXTLINE(readability-function-size) source-exception: rules=SOURCE_COMPLEXITY; reason=One session command loop keeps OPEN RUN and FINISH frame sequencing and committed-report failure isolation together; owner=CPP
void serve(SessionChannel &channel, const Callbacks &callbacks) {
  if (!callbacks.prepare || !callbacks.run || !callbacks.finish) {
    throw SessionError(2U, "session requires all engine-owned callbacks");
  }
  const auto open = parse_open(read_frame(channel));
  auto identity = callbacks.prepare(open);
  if (!json::is_lower_sha256(identity.initial_request_sha256) ||
      !std::holds_alternative<json::JsonObject>(
          identity.source_binding.storage)) {
    throw SessionError(
        4U, "session preparation returned incomplete source custody");
  }
  auto ready = response(open, 0U, "ready");
  append(ready, "initial_request_sha256",
         {.storage = identity.initial_request_sha256});
  append(ready, "session_work_limit", number(open.work_limit));
  append(ready, "source_binding", std::move(identity.source_binding));
  write_frame(channel, {.storage = std::move(ready)});
  std::uint64_t sequence = 0U;
  std::uint64_t completed = 0U;
  for (;;) {
    const auto command = parse_command(read_frame(channel));
    if (command.sequence != sequence + 1U) {
      throw SessionError(2U, "session command was replayed or reordered");
    }
    sequence = command.sequence;
    if (command.kind == CommandKind::finish) {
      break;
    }
    auto acknowledgement = response(open, sequence, "empty");
    if (command.kind == CommandKind::run) {
      if (command.work_count > open.work_limit - completed) {
        throw SessionError(2U, "RUN exceeds the remaining admitted work");
      }
      const auto actual = callbacks.run(command.work_count);
      if (actual != completed + command.work_count) {
        throw SessionError(4U, "owner completion differs from requested work");
      }
      completed = actual;
      acknowledgement = response(open, sequence, "completed");
      append(acknowledgement, "completed_work", number(command.work_count));
      append(acknowledgement, "completed_total_work", number(actual));
    }
    write_frame(channel, {.storage = std::move(acknowledgement)});
  }
  if (completed == 0U || completed > open.work_limit ||
      (!identity.allows_early_finish && completed != open.work_limit)) {
    throw SessionError(2U, "FINISH precedes the complete declared work");
  }
  std::array<std::byte, 1U> trailing{};
  if (channel.read(trailing) != 0U) {
    throw SessionError(2U, "FINISH requires controller input half-close");
  }
  auto report = callbacks.finish();
  // The callback has committed the report. No response/transport failure
  // after this point may cause the engine's ordinary failure writer to
  // replace it.
  try {
    auto object = response(open, sequence, "finished");
    append(object, "completed_total_work", number(completed));
    append(object, "report", std::move(report));
    write_frame(channel, {.storage = std::move(object)});
  } catch (const std::exception &error) {
    throw SessionError(4U, error.what(), true);
  }
}

// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One session process runner keeps CLI dispatch open/run/finish callback wiring and failure publication together; owner=CPP
int run_session_process(std::span<const std::string_view> arguments,
                        const SessionProcessCallbacks &callbacks) {
  if (arguments.size() != 4U ||
      (arguments[0U] != "forward" && arguments[0U] != "train") ||
      arguments[1U] != "--session" || arguments[2U] != "--report") {
    return 2;
  }
  try {
    ProcessSessionChannel channel;
    const auto directory = std::filesystem::current_path();
    const auto report =
        std::filesystem::absolute(std::filesystem::path(arguments[3U]))
            .lexically_normal();
    std::optional<contracts::protocol::RunnerRequest> request;
    std::optional<artifacts::PublicationPlan> plan;
    bool committed = false;
    try {
      serve(channel,
            {
                .prepare = [&](const Open &open) -> PreparedIdentity {
                  const auto &admitted_request = request.emplace(
                      contracts::protocol::parse_request(open.request_bytes));
                  const auto &admitted_plan = plan.emplace(
                      admitted_request, artifacts::PublicationLocations{
                                            .request_directory = directory,
                                            .report_destination = report,
                                        });
                  if (admitted_request.verb() != arguments[0U]) {
                    throw SessionError(2U, callbacks.messages.verb_mismatch);
                  }
                  const auto *reference =
                      std::getenv("KAMERTON_SOURCE_BINDING_REFERENCE");
                  if (reference == nullptr) {
                    throw SessionError(
                        4U, callbacks.messages.missing_source_reference);
                  }
                  const std::string_view reference_text(reference);
                  auto source = authenticate_source_binding(
                      directory,
                      std::as_bytes(std::span(reference_text.data(),
                                              reference_text.size())),
                      callbacks.source);
                  const auto train_schedule =
                      (arguments[0U] == "train" &&
                       contracts::protocol::has_train_sequence_control(
                           admitted_request))
                          ? preflight_cyclic_train_schedule(
                                admitted_request, directory, open.work_limit,
                                callbacks.messages)
                          : TrainSchedule::fixed_session();
                  if (callbacks.prepare(admitted_request, admitted_plan,
                                        directory,
                                        train_schedule) != open.work_limit) {
                    throw SessionError(2U,
                                       callbacks.messages.work_limit_mismatch);
                  }
                  return {
                      .initial_request_sha256 = admitted_request.sha256(),
                      .source_binding = std::move(source),
                      .allows_early_finish = arguments[0U] == "forward" ||
                                             train_schedule.is_cyclic(),
                  };
                },
                .run =
                    [&](std::uint32_t count) {
                      return callbacks.run(*request, *plan, count);
                    },
                .finish =
                    [&] {
                      callbacks.finish(*request, *plan);
                      committed = true;
                      return committed_report_reference(directory, report);
                    },
            });
      return 0;
    } catch (const SessionError &error) {
      if (plan.has_value() && !committed && !error.report_committed()) {
        callbacks.publish_control_failure(*request, *plan, error.exit_code(),
                                          "ordinary_session_control_failed",
                                          error.what());
        committed = true;
      }
      return error.exit_code();
    }
  } catch (const contracts::protocol::ProtocolError &error) {
    if (error.code() ==
        contracts::protocol::ProtocolErrorCode::invalid_request_schema) {
      return 2;
    }
    return 4;
  } catch (const std::exception &) {
    return 4;
  }
}

} // namespace kamerton::runner::ordinary_session
