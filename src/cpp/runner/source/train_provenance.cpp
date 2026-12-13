#include "kamerton/runner/train_provenance.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <variant>

#include "kamerton/configuration/detail/json.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/train_session_cursor.hpp"

namespace kamerton::runner {
namespace {
namespace protocol = contracts::protocol;
namespace wire = contracts::protocol::detail;

[[noreturn]] void fail(RunnerErrorCode code, std::string_view message) {
  throw RunnerError(code, message);
}

void require_step_identity(const wire::JsonValue &value,
                           std::span<const protocol::ArtifactReference> inputs,
                           const std::string &role) {
  const auto identity = protocol::parse_content_identity(value);
  const auto found =
      std::ranges::find(inputs, role, &protocol::ArtifactReference::name);
  if (found == inputs.end() || identity.name != role ||
      identity.contract_id != found->contract_id() ||
      identity.media_type != found->media_type() ||
      identity.byte_count != found->byte_count() ||
      identity.sha256 != found->sha256()) {
    fail(RunnerErrorCode::output_set_mismatch,
         "train step record does not bind its exact request artifact");
  }
}

struct ParsedTrainStep final {
  std::string_view ordinal;
  std::string_view incoming;
  std::string_view outgoing;
  const wire::JsonValue *input_identity;
  const wire::JsonValue *target_identity;
};

[[nodiscard]] std::string format_step_ordinal(std::size_t index) {
  const std::string decimal = std::to_string(index);
  return std::string(8U - std::min<std::size_t>(decimal.size(), 8U), '0') +
         decimal;
}

[[nodiscard]] ParsedTrainStep
parse_train_step_record(const wire::JsonValue &entry) {
  constexpr std::array fields{
      std::string_view{"step_ordinal"},
      std::string_view{"input_artifact_identity"},
      std::string_view{"target_artifact_identity"},
      std::string_view{"loss"},
      std::string_view{"incoming_parameter_generation_id"},
      std::string_view{"outgoing_parameter_generation_id"},
  };
  const auto &record = wire::require_object(entry, "train step");
  wire::require_exact_fields(record, fields, "train step");
  const auto &incoming = wire::require_string(
      wire::required(record, "incoming_parameter_generation_id", "train step"),
      "incoming generation");
  const auto &outgoing = wire::require_string(
      wire::required(record, "outgoing_parameter_generation_id", "train step"),
      "outgoing generation");
  if (!wire::is_lower_sha256(incoming) || !wire::is_lower_sha256(outgoing) ||
      !std::holds_alternative<wire::JsonNumber>(
          wire::required(record, "loss", "train step").storage)) {
    fail(RunnerErrorCode::invalid_json_format,
         "train step generation or loss is malformed");
  }
  const auto &reported_ordinal = wire::require_string(
      wire::required(record, "step_ordinal", "train step"), "step_ordinal");
  return {
      .ordinal = reported_ordinal,
      .incoming = incoming,
      .outgoing = outgoing,
      .input_identity =
          &wire::required(record, "input_artifact_identity", "train step"),
      .target_identity =
          &wire::required(record, "target_artifact_identity", "train step"),
  };
}

void bind_train_step_artifacts(
    const ParsedTrainStep &step, const std::string &ordinal,
    std::span<const protocol::ArtifactReference> inputs) {
  require_step_identity(*step.input_identity, inputs,
                        "step_" + ordinal + "_input");
  require_step_identity(*step.target_identity, inputs,
                        "step_" + ordinal + "_target");
}

struct TrainUpdateSides final {
  std::string_view before_gen;
  std::string_view after_gen;
  std::uint64_t first_count;
  std::uint64_t final_count;
};

[[nodiscard]] std::uint32_t
cyclic_step_pair_count(std::span<const protocol::ArtifactReference> inputs) {
  try {
    return protocol::train_sequence_pair_count(inputs);
  } catch (const protocol::ProtocolError &error) {
    fail(RunnerErrorCode::output_set_mismatch, error.what());
  }
}

void validate_cyclic_train_steps(
    const wire::JsonValue::Array &steps, const TrainUpdateSides &sides,
    std::span<const protocol::ArtifactReference> inputs) {
  if (steps.size() != 1U || sides.final_count <= sides.first_count ||
      sides.final_count - sides.first_count >
          protocol::maximum_train_session_work) {
    fail(RunnerErrorCode::output_set_mismatch,
         "cyclic train reports one final step record with valid session "
         "progress");
  }
  const auto completed = sides.final_count - sides.first_count;
  const auto pair_count = cyclic_step_pair_count(inputs);
  const auto final_index = TrainSessionCursor::final_pair_index_for(
      {.completed = completed, .pair_count = pair_count});
  const auto step = parse_train_step_record(steps.front());
  const auto ordinal = format_step_ordinal(final_index);
  if (step.ordinal != ordinal) {
    fail(RunnerErrorCode::output_set_mismatch,
         "train step ordinal differs from its expected step position");
  }
  bind_train_step_artifacts(step, ordinal, inputs);
  const bool valid_incoming = completed == 1U
                                  ? step.incoming == sides.before_gen
                                  : step.incoming != sides.before_gen;
  if (step.outgoing != sides.after_gen || !valid_incoming ||
      step.incoming == step.outgoing || sides.before_gen == sides.after_gen) {
    fail(RunnerErrorCode::output_set_mismatch,
         "cyclic train final step does not join update evidence");
  }
}

void validate_contiguous_train_steps(
    const wire::JsonValue::Array &steps, const TrainUpdateSides &sides,
    std::span<const protocol::ArtifactReference> inputs) {
  if (steps.empty()) {
    fail(RunnerErrorCode::output_set_mismatch,
         "a successful train reports one record per executed step");
  }
  std::string_view previous = sides.before_gen;
  for (std::size_t index = 0U; index < steps.size(); ++index) {
    const auto step = parse_train_step_record(steps[index]);
    const auto ordinal = format_step_ordinal(index);
    if (step.ordinal != ordinal || step.incoming != previous) {
      fail(RunnerErrorCode::output_set_mismatch,
           "train steps must be contiguous with a joined generation chain");
    }
    bind_train_step_artifacts(step, ordinal, inputs);
    previous = step.outgoing;
  }
  if (previous != sides.after_gen || sides.final_count < sides.first_count ||
      sides.final_count - sides.first_count != steps.size()) {
    fail(RunnerErrorCode::output_set_mismatch,
         "train update evidence does not join its final step");
  }
}

[[nodiscard]] TrainUpdateSides
extract_update_sides(const wire::JsonObject &provenance,
                     ReportCountMessages count_messages) {
  const auto &update = wire::require_object(
      wire::required(provenance, "update_evidence", "provenance"),
      "update_evidence");
  const auto side_of = [&](std::string_view key) -> const wire::JsonObject & {
    return wire::require_object(wire::required(update, key, "evidence"), key);
  };
  const auto &before = side_of("before");
  const auto &after = side_of("after");
  const auto generation_of = [](const wire::JsonObject &side,
                                std::string_view label) -> std::string_view {
    return wire::require_string(
        wire::required(side, "parameter_generation_id", label), "generation");
  };
  return {
      .before_gen = generation_of(before, "before"),
      .after_gen = generation_of(after, "after"),
      .first_count = canonical_report_count(
          wire::required(before, "update_count", "before"), count_messages),
      .final_count = canonical_report_count(
          wire::required(after, "update_count", "after"), count_messages),
  };
}

} // namespace

void validate_train_step_records(
    const wire::JsonObject &provenance,
    std::span<const protocol::ArtifactReference> inputs,
    ReportCountMessages count_messages) {
  const auto &steps = wire::require_array(
      wire::required(provenance, "train_steps", "provenance"), "train_steps");
  const auto sides = extract_update_sides(provenance, count_messages);
  if (protocol::has_train_sequence_control(inputs)) {
    validate_cyclic_train_steps(steps, sides, inputs);
    return;
  }
  validate_contiguous_train_steps(steps, sides, inputs);
}

wire::JsonValue make_train_step_record(const TrainStepRecordInputs &inputs) {
  using protocol::json_fields::append;
  const auto widened = static_cast<double>(inputs.loss);
  wire::JsonObject record;
  append(record, "step_ordinal", {.storage = std::string(inputs.step_ordinal)});
  append(record, "input_artifact_identity",
         protocol::content_identity_json(
             protocol::content_identity(inputs.input.get())));
  append(record, "target_artifact_identity",
         protocol::content_identity_json(
             protocol::content_identity(inputs.target.get())));
  append(record, "loss",
         {
             .storage =
                 wire::JsonNumber{
                     .lexeme = configuration::detail::format_canonical_number(
                         widened),
                     .value = widened,
                 },
         });
  append(record, "incoming_parameter_generation_id",
         {.storage = std::string(inputs.incoming_generation)});
  append(record, "outgoing_parameter_generation_id",
         {.storage = std::string(inputs.outgoing_generation)});
  return {.storage = std::move(record)};
}

} // namespace kamerton::runner
