#include "kamerton/contracts/protocol/forward_sequence.hpp"

#include <algorithm>
#include <array>
#include <set>

#include "sequence_control_internal.hpp"

namespace kamerton::contracts::protocol {
namespace {

struct ForwardInventory final {
  std::vector<std::string_view> roles;
  std::set<std::pair<std::string, std::string>> identities;
  bool parameters = false;
  bool producer = false;
  bool reset = false;
  bool control = false;

  void consume_json(std::string_view role) {
    producer = producer || role == "parameter_state_report";
    reset = reset || role == "last_reset_event";
    if (role == forward_sequence_control_role) {
      if (control) {
        detail::refuse_sequence(
            "forward sequence control must occur exactly once");
      }
      control = true;
    }
  }

  void consume_tensor(const ArtifactReference &input) {
    const std::string_view role = input.name();
    if (role == "parameters") {
      parameters = true;
      return;
    }
    if (role.size() != 19U || !role.starts_with("step_") ||
        role.substr(13U) != "_input") {
      detail::refuse_sequence(
          "forward sequence requires exact eight-digit input roles");
    }
    if (!identities.emplace(input.byte_count(), input.sha256()).second) {
      detail::refuse_sequence(
          "forward sequence requires distinct input artifact identities");
    }
    roles.push_back(role);
  }

  void consume(const ArtifactReference &input) {
    constexpr std::array protocol_roles{
        std::string_view("parameter_state_report"),
        std::string_view("last_reset_event"),
        forward_sequence_control_role,
    };
    const bool json =
        std::ranges::find(protocol_roles, input.name()) != protocol_roles.end();
    if (json && (input.contract_id() != engine_protocol_contract_id ||
                 input.media_type() != "application/json")) {
      detail::refuse_sequence(
          "forward producer authority requires the protocol JSON format");
    }
    if (!json && (input.contract_id() != detail::tensorpack_contract_id ||
                  input.media_type() != detail::tensorpack_media_type)) {
      detail::refuse_sequence(
          "forward requires the declared TensorPack contract and media type");
    }
    if (json) {
      consume_json(input.name());
    } else {
      consume_tensor(input);
    }
  }

  void require_complete() const {
    if (!parameters || !control || roles.empty() ||
        roles.size() > maximum_forward_sequence_inputs ||
        (reset && !producer)) {
      detail::refuse_sequence(
          "forward sequence requires control and 1..2045 distinct ordered "
          "input files");
    }
  }
};

void require_contiguous(std::vector<std::string_view> &roles) {
  std::ranges::sort(roles);
  for (std::size_t index = 0U; index < roles.size(); ++index) {
    const auto parsed = detail::parse_eight_digit_ordinal(
        roles[index].substr(5U, 8U),
        {
            .length_error = "forward input ordinals require eight ASCII digits",
            .digits_error =
                "forward control/ordinal requires canonical unsigned digits",
        });
    if (parsed != index) {
      detail::refuse_sequence(
          "forward input ordinals must be contiguous from zero");
    }
  }
}

} // namespace

bool has_forward_sequence_inputs(const RunnerRequest &request) {
  return std::ranges::any_of(request.inputs(), [](const auto &input) {
    return input.name() == forward_sequence_control_role ||
           input.name().starts_with("step_");
  });
}

std::vector<std::string_view>
forward_sequence_inputs(const RunnerRequest &request) {
  ForwardInventory inventory;
  for (const auto &input : request.inputs()) {
    inventory.consume(input);
  }
  inventory.require_complete();
  require_contiguous(inventory.roles);
  return inventory.roles;
}

std::uint32_t forward_sequence_count(const RunnerRequest &request,
                                     std::span<const std::byte> control,
                                     ForwardSequenceMode mode) {
  const auto roles = forward_sequence_inputs(request);
  const bool session = mode == ForwardSequenceMode::session_maximum;
  return detail::parse_canonical_sequence_count(
      control,
      {
          .label = "forward control",
          .schema = forward_sequence_control_schema,
          .count_field = "forward_count",
          .minimum = static_cast<std::uint32_t>(roles.size()),
          .maximum = session ? maximum_forward_session_work
                             : maximum_forward_sequence_count,
          .schema_error = "forward control schema/count differs",
          .digits_error =
              "forward control/ordinal requires canonical unsigned digits",
          .range_error =
              session
                  ? "forward control requires canonical integer K <= maximum "
                    "<= 2147483647"
                  : "forward control requires canonical integer K <= N <= 4096",
      });
}

} // namespace kamerton::contracts::protocol
