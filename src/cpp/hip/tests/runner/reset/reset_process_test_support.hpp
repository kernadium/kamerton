#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../../test/protocol_json_test_support.hpp"
#include "../../../source/optimizer/optimizer_internal.hpp"
#include "../../../source/runner/reset/reset_internal.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../runner_test_support.hpp"
#include "../training/train_step_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/neuron_reset.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/reset.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "reset_test_support.hpp"

namespace kamerton::hip::runner::reset_process_test_support {

using namespace kamerton::hip::runner::process_test_aliases;

namespace optimizer = kamerton::hip::optimizer;
namespace config = kamerton::configuration;
namespace support = runner::test_support;
namespace training = runner::train_step_test_support;
namespace reset = runner::reset_test_support;

/** cpp_hip's documented reset-generation domain, restated here as this KAT's
 * own constant (source/optimizer/reset_event.cpp). */
inline constexpr std::string_view reset_generation_domain =
    "kamerton:cpp_hip:reset-generation:1\n";

[[nodiscard]] inline const std::string &text(const json::JsonValue &value) {
  return surgery::text_value(value);
}

[[nodiscard]] inline json::JsonValue string_value(std::string_view value) {
  return {.storage = std::string(value)};
}

using ::kamerton::test::append_field;

[[nodiscard]] inline std::vector<std::byte>
decision_bytes(std::string_view identity) {
  return ::kamerton::artifacts::read_bounded_file(
      std::filesystem::path(KAMERTON_RUNNER_REPOSITORY) / "spec/decisions" /
          (std::string(identity) + ".json"),
      4194304U);
}

/** The neuron_reset_event_output member of the retained PROTOCOL-001 bytes. */
[[nodiscard]] inline json::JsonValue event_rule() {
  auto document = json::parse_protocol_json(decision_bytes("PROTOCOL-001"));
  auto &value = member(document, "normative_value");
  return std::move(member(value, "neuron_reset_event_output"));
}

[[nodiscard]] inline std::vector<std::string>
names_of(const json::JsonValue &array) {
  std::vector<std::string> names;
  for (const auto &entry : std::get<json::JsonValue::Array>(array.storage)) {
    names.push_back(text(entry));
  }
  std::ranges::sort(names);
  return names;
}

[[nodiscard]] inline std::vector<std::string>
keys_of(const json::JsonObject &object) {
  std::vector<std::string> names(object.names.begin(), object.names.end());
  std::ranges::sort(names);
  return names;
}

/** canonical-reference neuron_reset_material.py slice digest, restated: domain,
 * parameter name, \0fp32\0, decimal shape, \0, little-endian binary32. */
[[nodiscard]] inline std::string slice_digest(std::string_view name,
                                              std::span<const float> values) {
  static constexpr char domain_bytes[] = "kamerton.neuron-reset-slice/v1\0";
  constexpr std::string_view domain(
      std::span(domain_bytes).first<sizeof(domain_bytes) - 1U>());
  static_assert(domain.size() == 31U);
  static_assert(domain.back() == '\0');
  static_assert(domain[domain.size() - 2U] == '1');
  std::vector<std::byte> framed = support::bytes(domain);
  const auto append_text = [&framed](std::string_view part) {
    const auto view = support::bytes(part);
    framed.insert(framed.end(), view.begin(), view.end());
  };
  append_text(name);
  append_text(std::string_view(std::span("\0fp32\0").first<6U>()));
  append_text(std::to_string(values.size()));
  append_text(std::string_view(std::span("\0").first<1U>()));
  for (const float value : values) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (std::size_t byte = 0U; byte < 4U; ++byte) {
      framed.push_back(static_cast<std::byte>((bits >> (8U * byte)) & 0xffU));
    }
  }
  return kamerton::cryptography::sha256_hex(framed);
}

[[nodiscard]] inline std::string block_name(std::uint64_t block_number,
                                            std::string_view matrix) {
  const std::string digits = std::to_string(block_number);
  return "blocks." + std::string(8U - digits.size(), '0') + digits + "." +
         std::string(matrix) + ".weight";
}

/** The three selected slices of one coordinate read from a registry. */
[[nodiscard]] inline engine::NeuronResetWeights
selected_slices(const engine::ParameterRegistry &registry,
                const config::ModelConfiguration &model,
                const reset::Coordinate &coordinate) {
  const auto width = static_cast<std::size_t>(model.model_width());
  const auto inner = static_cast<std::size_t>(model.intermediate_width());
  const auto index = static_cast<std::size_t>(coordinate.intermediate_index);
  const auto values = [&](std::string_view matrix) {
    const auto *entry =
        registry.find(block_name(coordinate.block_number, matrix));
    expect(entry != nullptr, "registry lacks a selected block matrix");
    return entry->tensor().values();
  };
  engine::NeuronResetWeights slices;
  for (std::size_t model_index = 0U; model_index < width; ++model_index) {
    slices.up_projection_row.push_back(
        values("up_projection")[(index * width) + model_index]);
    slices.gate_projection_row.push_back(
        values("gate_projection")[(index * width) + model_index]);
    slices.down_projection_column.push_back(
        values("down_projection")[(model_index * inner) + index]);
  }
  return slices;
}

[[nodiscard]] inline bool same_bits(std::span<const float> left,
                                    std::span<const float> right) {
  return std::ranges::equal(left, right, [](float first, float second) {
    return std::bit_cast<std::uint32_t>(first) ==
           std::bit_cast<std::uint32_t>(second);
  });
}

[[nodiscard]] inline bool
same_weights(const engine::NeuronResetWeights &left,
             const engine::NeuronResetWeights &right) {
  return same_bits(left.up_projection_row, right.up_projection_row) &&
         same_bits(left.gate_projection_row, right.gate_projection_row) &&
         same_bits(left.down_projection_column, right.down_projection_column);
}

/** Whether one flat element index of a registry entry is inside a selected
 * slice of one of the coordinates. */
[[nodiscard]] inline bool
is_selected(std::string_view name, std::size_t element,
            const config::ModelConfiguration &model,
            std::span<const reset::Coordinate> coordinates) {
  const auto width = static_cast<std::size_t>(model.model_width());
  const auto inner = static_cast<std::size_t>(model.intermediate_width());
  return std::ranges::any_of(coordinates, [&](const auto &coordinate) {
    const auto index = static_cast<std::size_t>(coordinate.intermediate_index);
    const bool row = element / width == index;
    const bool column = element % inner == index;
    return (name == block_name(coordinate.block_number, "up_projection") &&
            row) ||
           (name == block_name(coordinate.block_number, "gate_projection") &&
            row) ||
           (name == block_name(coordinate.block_number, "down_projection") &&
            column);
  });
}

/** Every element outside the selected slices keeps its exact bits. */
inline void expect_untouched(const engine::ParameterRegistry &before,
                             const engine::ParameterRegistry &after,
                             const config::ModelConfiguration &model,
                             std::span<const reset::Coordinate> coordinates) {
  expect(before.entries().size() == after.entries().size(),
         "reset changed the parameter inventory");
  for (std::size_t entry = 0U; entry < before.entries().size(); ++entry) {
    const auto &name = before.entries()[entry].canonical_name();
    const auto previous = before.entries()[entry].tensor().values();
    const auto next = after.entries()[entry].tensor().values();
    for (std::size_t element = 0U; element < previous.size(); ++element) {
      if (!is_selected(name, element, model, coordinates)) {
        CAPTURE(name);
        CAPTURE(element);
        expect(std::bit_cast<std::uint32_t>(previous[element]) ==
                   std::bit_cast<std::uint32_t>(next[element]),
               "reset changed an unselected parameter element");
      }
    }
  }
}

/** OPT-AGE-001 update cohort of one block-intermediate coordinate. */
[[nodiscard]] inline std::uint64_t
cohort_of(const config::ModelConfiguration &model,
          const reset::Coordinate &coordinate) {
  const auto width = static_cast<std::uint64_t>(model.model_width());
  const auto inner = static_cast<std::uint64_t>(model.intermediate_width());
  return width + (coordinate.block_number * (width + inner)) + width +
         coordinate.intermediate_index;
}

/** Everything the independent event projection is built from. */
struct EventSources final {
  std::string request_sha256;
  std::string initialization_sha256;
  std::string optimizer_variant;
  std::string pre_generation;
  std::string pre_ledger_sha256;
  std::string post_ledger_sha256;
  std::vector<reset::Coordinate> coordinates;
  std::vector<engine::NeuronResetWeights> slices;
};

/** The PROTOCOL-001 event projection with the post-generation key omitted,
 * built from the decision's field lists and value representations and from
 * independently hashed artifacts, never from cpp_hip's event encoder. */
[[nodiscard]] inline json::JsonValue
projection(const EventSources &sources, const config::ModelConfiguration &model,
           std::string_view schema) {
  json::JsonValue::Array slices;
  for (std::size_t index = 0U; index < sources.coordinates.size(); ++index) {
    const auto &coordinate = sources.coordinates[index];
    const auto &values = sources.slices[index];
    json::JsonObject digests;
    append_field(digests, "down_projection_column",
                 string_value(slice_digest(
                     block_name(coordinate.block_number, "down_projection"),
                     values.down_projection_column)));
    append_field(digests, "gate_projection_row",
                 string_value(slice_digest(
                     block_name(coordinate.block_number, "gate_projection"),
                     values.gate_projection_row)));
    append_field(digests, "up_projection_row",
                 string_value(slice_digest(
                     block_name(coordinate.block_number, "up_projection"),
                     values.up_projection_row)));
    json::JsonObject slice;
    append_field(slice, "block_number",
                 string_value(std::to_string(coordinate.block_number)));
    append_field(slice, "intermediate_index",
                 string_value(std::to_string(coordinate.intermediate_index)));
    append_field(slice, "neuron_reset_generation",
                 {.storage = json::JsonNumber{.lexeme = "1", .value = 1.0}});
    append_field(slice, "reset_slice_sha256", {.storage = std::move(digests)});
    append_field(slice, "update_cohort_ordinal",
                 string_value(std::to_string(cohort_of(model, coordinate))));
    slices.push_back({.storage = std::move(slice)});
  }
  json::JsonObject root;
  append_field(root, "action_identity_sha256",
               string_value(sources.request_sha256));
  const auto versions = [](config::VersionCategory category) {
    const auto text = config::record_version_map_json(
        config::SemanticRecord::neuron_reset_event, category);
    return json::parse_protocol_json(std::as_bytes(std::span(text)));
  };
  append_field(root, "file_format_versions",
               versions(config::VersionCategory::file_format));
  append_field(root, "initialization_event_identity_sha256",
               string_value(sources.initialization_sha256));
  append_field(root, "optimizer_variant",
               string_value(sources.optimizer_variant));
  append_field(root, "parameter_seed", string_value("0x0000000000000007"));
  append_field(root, "policy_identity_sha256", {.storage = nullptr});
  append_field(root, "post_neuron_reset_generation_ledger_sha256",
               string_value(sources.post_ledger_sha256));
  append_field(root, "pre_neuron_reset_generation_ledger_sha256",
               string_value(sources.pre_ledger_sha256));
  append_field(root, "pre_parameter_generation_id",
               string_value(sources.pre_generation));
  append_field(root, "protocol_versions",
               versions(config::VersionCategory::protocol));
  append_field(root, "schema", string_value(schema));
  append_field(root, "selected_slices", {.storage = std::move(slices)});
  append_field(root, "spec_versions", versions(config::VersionCategory::spec));
  return {.storage = std::move(root)};
}

[[nodiscard]] inline std::string
generation_of(std::span<const std::byte> canonical) {
  std::vector<std::byte> preimage = support::bytes(reset_generation_domain);
  preimage.insert(preimage.end(), canonical.begin(), canonical.end());
  return kamerton::cryptography::sha256_hex(preimage);
}

/** PROTOCOL-001 neuron_reset_event_output: the field lists match the decision,
 * the post generation is SHA-256(cpp_hip domain || RFC 8785 projection without
 * the post key), and the emitted bytes are exactly that projection plus the
 * key. */
inline void expect_decision_event(std::span<const std::byte> event_bytes,
                                  const EventSources &sources,
                                  const config::ModelConfiguration &model) {
  const auto rule = event_rule();
  auto expected = projection(sources, model, text(member(rule, "body_schema")));
  auto root_names = names_of(member(rule, "root_fields"));
  std::erase(root_names, "post_parameter_generation_id");
  expect(keys_of(std::get<json::JsonObject>(expected.storage)) == root_names,
         "event projection fields differ from the decision");
  for (const auto &slice : std::get<json::JsonValue::Array>(
           member(expected, "selected_slices").storage)) {
    expect(keys_of(std::get<json::JsonObject>(slice.storage)) ==
               names_of(member(rule, "selected_slice_fields")),
           "event slice fields differ from the decision");
  }
  const auto derived =
      generation_of(json::canonicalize_protocol_json(expected));
  const auto event = json::parse_protocol_json(event_bytes);
  expect(text(member(event, "post_parameter_generation_id")) == derived,
         "post generation differs from the decision formula");
  auto &root = std::get<json::JsonObject>(expected.storage);
  append_field(root, "post_parameter_generation_id", string_value(derived));
  expect(std::ranges::equal(json::canonicalize_protocol_json(expected),
                            event_bytes),
         "event bytes are not the projection plus its post generation");
  // The forbidden variant keeps the post key as null: it must differ.
  root.values.back().storage = nullptr;
  expect(generation_of(json::canonicalize_protocol_json(expected)) != derived,
         "the null-post-key projection does not discriminate the rule");
}

struct ResetRow final {
  training::TrainingCase row;
  std::vector<reset::Coordinate> coordinates;
  /** Oracle bits of the first coordinate at generation 1, when pinned. */
  std::optional<std::array<std::uint32_t, 6U>> oracle;
};

[[nodiscard]] inline std::array<std::uint32_t, 6U>
bits_of(const engine::NeuronResetWeights &weights) {
  expect(weights.up_projection_row.size() == 2U,
         "oracle rows cover the width-two model only");
  return {std::bit_cast<std::uint32_t>(weights.up_projection_row[0U]),
          std::bit_cast<std::uint32_t>(weights.up_projection_row[1U]),
          std::bit_cast<std::uint32_t>(weights.gate_projection_row[0U]),
          std::bit_cast<std::uint32_t>(weights.gate_projection_row[1U]),
          std::bit_cast<std::uint32_t>(weights.down_projection_column[0U]),
          std::bit_cast<std::uint32_t>(weights.down_projection_column[1U])};
}

[[nodiscard]] inline std::filesystem::path
run_reset(const reset::ResetFixture &fixture, bool bf16) {
  return process::run_process_case(
      "reset-neurons", "reset-neurons", reset::reset_request(fixture, bf16),
      fixture.inputs, 0, "ordinary reset-neurons process failed");
}

} // namespace kamerton::hip::runner::reset_process_test_support
