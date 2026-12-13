#include "kamerton/contracts/protocol/train_sequence.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

#include "sequence_control_internal.hpp"

namespace kamerton::contracts::protocol {
namespace {

constexpr std::string_view train_sequence_control_schema =
    "kamerton.train-sequence-control/v1";

struct TrainPairSlots final {
  const ArtifactReference *input = nullptr;
  const ArtifactReference *target = nullptr;
};

void consume_train_step_role(const ArtifactReference &input,
                             std::map<std::uint32_t, TrainPairSlots> &pairs) {
  if (input.contract_id() != detail::tensorpack_contract_id ||
      input.media_type() != detail::tensorpack_media_type) {
    detail::refuse_sequence(
        "train sequence step pairs require TensorPack format");
  }
  const std::string_view role = input.name();
  if (role.size() < 14U) {
    detail::refuse_sequence(
        "train sequence step roles require eight ASCII digits");
  }
  const auto index = detail::parse_eight_digit_ordinal(
      role.substr(5U, 8U),
      {
          .length_error =
              "train sequence step ordinals require eight ASCII digits",
          .digits_error = "train control requires canonical unsigned digits",
      });
  const std::string_view suffix = role.substr(13U);
  auto &slot = pairs[index];
  if (suffix == "_input" && slot.input == nullptr) {
    slot.input = &input;
    return;
  }
  if (suffix == "_target" && slot.target == nullptr) {
    slot.target = &input;
    return;
  }
  detail::refuse_sequence(
      "train sequence step roles must pair unique _input and _target");
}

void require_contiguous_distinct_pairs(
    const std::map<std::uint32_t, TrainPairSlots> &pairs) {
  if (pairs.empty() || pairs.size() > maximum_train_sequence_pairs) {
    detail::refuse_sequence(train_sequence_pair_bounds_error);
  }
  using PairIdentity = std::tuple<std::string_view, std::string_view,
                                  std::string_view, std::string_view>;
  std::set<PairIdentity> seen;
  std::uint32_t expected = 0U;
  for (const auto &[index, slot] : pairs) {
    if (index != expected || slot.input == nullptr || slot.target == nullptr) {
      detail::refuse_sequence(
          "train sequence step ordinals must be contiguous complete pairs");
    }
    const PairIdentity key{slot.input->byte_count(), slot.input->sha256(),
                           slot.target->byte_count(), slot.target->sha256()};
    if (!seen.insert(key).second) {
      detail::refuse_sequence(
          "train sequence requires distinct (input, target) pair identities");
    }
    ++expected;
  }
}

} // namespace

bool has_train_sequence_control(
    std::span<const ArtifactReference> inputs) noexcept {
  return std::ranges::any_of(inputs, [](const auto &input) {
    return input.name() == train_sequence_control_role;
  });
}

bool has_train_sequence_control(const RunnerRequest &request) noexcept {
  return has_train_sequence_control(request.inputs());
}

std::uint32_t
train_sequence_pair_count(std::span<const ArtifactReference> inputs) {
  bool control = false;
  std::map<std::uint32_t, TrainPairSlots> pairs;
  for (const auto &input : inputs) {
    if (input.name() == train_sequence_control_role) {
      if (control || input.contract_id() != engine_protocol_contract_id ||
          input.media_type() != "application/json") {
        detail::refuse_sequence(
            "train_sequence_control must occur once as protocol JSON");
      }
      control = true;
    } else if (input.name().starts_with("step_")) {
      consume_train_step_role(input, pairs);
    }
  }
  if (!control) {
    detail::refuse_sequence("train sequence requires train_sequence_control");
  }
  require_contiguous_distinct_pairs(pairs);
  return static_cast<std::uint32_t>(pairs.size());
}

std::uint32_t train_sequence_pair_count(const RunnerRequest &request) {
  return train_sequence_pair_count(request.inputs());
}

std::uint32_t train_sequence_step_count(std::uint32_t pair_count,
                                        std::span<const std::byte> control) {
  return detail::parse_canonical_sequence_count(
      control,
      {
          .label = "train control",
          .schema = train_sequence_control_schema,
          .count_field = "step_count",
          .minimum = pair_count,
          .maximum = maximum_train_session_work,
          .schema_error = "train control schema/count differs",
          .digits_error = "train control requires canonical unsigned digits",
          .range_error = train_sequence_step_bounds_error,
      });
}

} // namespace kamerton::contracts::protocol
