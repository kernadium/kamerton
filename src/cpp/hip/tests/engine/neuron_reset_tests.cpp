#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "../../source/runner/runner_internal.hpp"
#include "engine_test_support.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/neuron_reset.hpp"
#include "kamerton/hip/random_number_generation/neuron_reset_address.hpp"

namespace {
namespace engine = kamerton::hip::engine;
namespace rng = kamerton::hip::random_number_generation;
namespace json = kamerton::hip::runner::detail;
namespace support = engine::test_support;
using support::expect;

/** The tests run from the repository root (ctest WORKING_DIRECTORY). */
constexpr std::string_view prng_decision = "spec/decisions/PRNG-001.json";

[[nodiscard]] const json::JsonValue &field(const json::JsonValue &value,
                                           std::string_view name) {
  return json::required(json::require_object(value, "decision"), name,
                        "decision");
}

[[nodiscard]] std::uint64_t number(const json::JsonValue &value) {
  return static_cast<std::uint64_t>(
      std::get<json::JsonNumber>(value.storage).value);
}

struct IntegerRepresentation final {
  int base;
  std::string_view role;
};

[[nodiscard]] std::uint64_t
unsigned_integer(const json::JsonValue &value,
                 IntegerRepresentation representation) {
  const auto role = representation.role;
  const auto &text = json::require_string(value, role);
  std::uint64_t parsed = 0U;
  const auto [end, error] =
      std::from_chars(text.data(), std::next(text.data(), std::ssize(text)),
                      parsed, representation.base);
  expect(error == std::errc{} &&
             end == std::next(text.data(), std::ssize(text)),
         std::string("decision ") + std::string(role) +
             " is not an unsigned 64-bit value");
  return parsed;
}

[[nodiscard]] std::uint64_t decimal(const json::JsonValue &value) {
  return unsigned_integer(value, {.base = 10, .role = "decimal"});
}

[[nodiscard]] std::uint64_t hexadecimal(const json::JsonValue &value) {
  return unsigned_integer(value, {.base = 16, .role = "hexadecimal"});
}

/** PRNG-001 matrix_role_ordinals of one block. */
[[nodiscard]] std::uint64_t role_ordinal(std::string_view role,
                                         std::uint64_t block_number) {
  if (role == "block_up_projection_weight") {
    return 1U + (3U * block_number);
  }
  if (role == "block_gate_projection_weight") {
    return 2U + (3U * block_number);
  }
  expect(role == "block_down_projection_weight",
         "decision address KAT names an unknown matrix role");
  return 3U + (3U * block_number);
}

/** One small-slice address row checked against the cpp_hip address function. */
struct AddressRow final {
  const json::JsonValue *row;
  std::uint64_t generation;
  std::uint32_t attempt;
};

TEST_CASE("Should reproduce every PRNG-001 address KAT when explicit "
          "neuron reset addresses are derived") {
  // Given: the address_kats of the operative PRNG-001 decision, read from its
  // retained bytes rather than restated.
  const auto document =
      json::parse_protocol_json(support::read_bytes(prng_decision));
  const auto &kats =
      field(field(field(document, "normative_value"), "explicit_neuron_reset"),
            "address_kats");
  const auto &small = field(kats, "small_slice");
  const std::uint64_t width = number(field(small, "model_width"));
  const std::uint64_t inner = number(field(small, "intermediate_width"));
  const std::uint64_t block = number(field(small, "block_number"));
  const std::uint64_t intermediate = number(field(small, "intermediate_index"));
  std::vector<AddressRow> rows;
  for (const auto &row : json::require_array(
           field(small, "first_generation_attempt_zero"), "rows")) {
    rows.push_back({.row = &row, .generation = 1U, .attempt = 0U});
  }
  rows.push_back({.row = &field(small, "second_generation_attempt_zero"),
                  .generation = 2U,
                  .attempt = 0U});
  const auto &model_indices =
      json::require_array(field(small, "model_indices"), "model indices");
  // When: json::require_string exercises the stated case inputs.
  std::size_t checked = 0U;
  for (const auto &entry : rows) {
    const auto &role =
        // Then: every attempt-zero row reproduces its stream, lanes and the
        // GRAPH-001 row-major block counter of each model index.
        json::require_string(field(*entry.row, "matrix_role"), "matrix_role");
    CAPTURE(role);
    const auto &counters = json::require_array(
        field(*entry.row, "block_counter_by_model_index_decimal"), "counters");
    for (std::size_t index = 0U; index < model_indices.size(); ++index) {
      const std::uint64_t model_index = number(model_indices[index]);
      const std::uint64_t element = role == "block_down_projection_weight"
                                        ? (model_index * inner) + intermediate
                                        : (intermediate * width) + model_index;
      expect(element == decimal(counters[index]),
             "row-major element index differs from the decision");
      const auto address = rng::neuron_reset_address(
          {.random_matrix_ordinal = role_ordinal(role, block),
           .neuron_reset_generation = entry.generation,
           .element_index = element},
          entry.attempt);
      expect(
          address.stream_id ==
                  hexadecimal(field(*entry.row, "stream_id_hex")) &&
              address.block_counter == element &&
              address.first_lane == number(field(*entry.row, "first_lane")) &&
              address.second_lane == number(field(*entry.row, "second_lane")),
          "explicit neuron reset address differs from the decision KAT");
      ++checked;
    }
  }
  for (const auto &[name, attempt] :
       {std::pair{std::string_view{"same_slice_attempt_one"}, 1U},
        std::pair{std::string_view{"same_slice_attempt_two"}, 2U}}) {
    const auto &row = field(small, name);
    const auto address = rng::neuron_reset_address(
        {.random_matrix_ordinal = role_ordinal(
             json::require_string(field(row, "matrix_role"), "role"), block),
         .neuron_reset_generation = 1U,
         .element_index = 0U},
        attempt);
    expect(address.stream_id == hexadecimal(field(row, "stream_id_hex")) &&
               address.first_lane == number(field(row, "first_lane")) &&
               address.second_lane == number(field(row, "second_lane")),
           "sampler-attempt stream or lane differs from the decision KAT");
    ++checked;
  }
  const auto &maximum = field(kats, "maximum_boundary");
  const auto boundary = rng::neuron_reset_address(
      {.random_matrix_ordinal = number(field(maximum, "random_matrix_ordinal")),
       .neuron_reset_generation =
           number(field(maximum, "neuron_reset_generation")),
       .element_index = decimal(field(maximum, "block_counter_decimal"))},
      static_cast<std::uint32_t>(number(field(maximum, "sampler_attempt"))));
  expect(boundary.stream_id == hexadecimal(field(maximum, "stream_id_hex")) &&
             boundary.first_lane == number(field(maximum, "first_lane")) &&
             boundary.second_lane == number(field(maximum, "second_lane")),
         "maximum-boundary address differs from the decision KAT");
  ++checked;
  const auto &refusal = field(kats, "next_generation_refusal");
  bool refused = false;
  try {
    static_cast<void>(rng::neuron_reset_address(
        {.random_matrix_ordinal = 300'000'000U,
         .neuron_reset_generation =
             number(field(refusal, "candidate_neuron_reset_generation")),
         .element_index = 0U},
        0U));
  } catch (const rng::NeuronResetAddressError &) {
    refused = true;
  }
  expect(refused, "the generation past the domain was addressed");
  ++checked;
  // The decision carries four attempt-zero rows over two model indices each,
  // two later-attempt rows, the boundary and the refusal: a silent empty
  // traversal would count fewer.
  expect(checked == 12U, "not every decision address KAT was executed");
}

TEST_CASE("Should refuse an address when any explicit neuron reset operand is "
          "outside its bound") {
  struct OperandRow final {
    std::string_view case_id;
    std::uint64_t ordinal;
    std::uint64_t generation;
    std::uint64_t element;
    std::uint32_t attempt;
  };
  constexpr std::uint64_t maximum_element = 4'611'686'014'132'420'608U;
  for (const OperandRow &row :
       {OperandRow{.case_id = "input_projection_ordinal",
                   .ordinal = 0U,
                   .generation = 1U,
                   .element = 0U,
                   .attempt = 0U},
        OperandRow{.case_id = "output_projection_ordinal",
                   .ordinal = 300'000'001U,
                   .generation = 1U,
                   .element = 0U,
                   .attempt = 0U},
        OperandRow{.case_id = "generation_zero",
                   .ordinal = 1U,
                   .generation = 0U,
                   .element = 0U,
                   .attempt = 0U},
        OperandRow{.case_id = "element_past_maximum",
                   .ordinal = 1U,
                   .generation = 1U,
                   .element = maximum_element + 1U,
                   .attempt = 0U},
        OperandRow{.case_id = "attempt_past_window",
                   .ordinal = 1U,
                   .generation = 1U,
                   .element = 0U,
                   .attempt = 256U}}) {
    CAPTURE(row.case_id);
    // Given: one operand just outside its PRNG-001 bound.
    bool refused = false;
    // When: the address is derived.
    try {
      static_cast<void>(
          rng::neuron_reset_address({.random_matrix_ordinal = row.ordinal,
                                     .neuron_reset_generation = row.generation,
                                     .element_index = row.element},
                                    row.attempt));
    } catch (const rng::NeuronResetAddressError &) {
      refused = true;
    }
    // Then: it is refused before any stream is formed.
    expect(refused, "an out-of-bound neuron reset operand was addressed");
  }
}

[[nodiscard]] kamerton::configuration::ModelConfiguration reset_model() {
  // model_width 2, intermediate_width 3 and block_count 2: the runner train
  // and reset fixtures' model.
  std::string payload(support::current_graph_payload);
  support::replace_once(payload, "\"input_width\":64", "\"input_width\":2");
  support::replace_once(payload, "\"intermediate_width\":170",
                        "\"intermediate_width\":3");
  support::replace_once(payload, "\"model_width\":64", "\"model_width\":2");
  support::replace_once(payload, "\"output_width\":64", "\"output_width\":3");
  return support::admit_payload(payload).model_configuration();
}

/** One oracle row: coordinate, key, generation and expected binary32 bits. */
struct MaterialRow final {
  std::string_view case_id;
  std::uint64_t seed;
  std::uint64_t block_number;
  std::uint64_t intermediate_index;
  std::uint32_t generation;
  std::array<std::uint32_t, 2U> up_projection_row;
  std::array<std::uint32_t, 2U> gate_projection_row;
  std::array<std::uint32_t, 2U> down_projection_column;
};

[[nodiscard]] bool same_bits(std::span<const float> values,
                             const std::array<std::uint32_t, 2U> &expected) {
  return values.size() == expected.size() &&
         std::bit_cast<std::uint32_t>(values[0U]) == expected[0U] &&
         std::bit_cast<std::uint32_t>(values[1U]) == expected[1U];
}

TEST_CASE("Should materialize the oracle bits when a reset coordinate is "
          "reset") {
  // Given: expected bits derived directly from the PRNG-001 specification
  // (Philox-4x32-10 counter stream, full-24 uniform conversion, Marsaglia
  // polar normal window with high-precision log, role scales, and address),
  // matching the canonical reference materialization bit for bit.
  constexpr std::array rows{
      MaterialRow{.case_id = "block1_intermediate2_generation1",
                  .seed = 7U,
                  .block_number = 1U,
                  .intermediate_index = 2U,
                  .generation = 1U,
                  .up_projection_row = {0xbe1591c5U, 0x3e721fc4U},
                  .gate_projection_row = {0xbe03121eU, 0x3da97483U},
                  .down_projection_column = {0x3ec3815bU, 0xbdde2620U}},
      MaterialRow{.case_id = "block0_intermediate0_generation2",
                  .seed = 7U,
                  .block_number = 0U,
                  .intermediate_index = 0U,
                  .generation = 2U,
                  .up_projection_row = {0x3f4038d0U, 0xbec7ac56U},
                  .gate_projection_row = {0xbe16ade9U, 0x3f199403U},
                  .down_projection_column = {0xbdd35d94U, 0x3f38aa00U}},
      MaterialRow{.case_id = "maximum_generation_wide_seed",
                  .seed = 0x0123'4567'89ab'cdefU,
                  .block_number = 1U,
                  .intermediate_index = 0U,
                  .generation = 30'023'997U,
                  .up_projection_row = {0xbe85e909U, 0xbf5ebfd3U},
                  .gate_projection_row = {0xbeac90d4U, 0x3fb033d6U},
                  .down_projection_column = {0x3e6d98feU, 0x3e8e42a5U}}};
  const auto model = reset_model();
  for (const auto &row : rows) {
    CAPTURE(row.case_id);
    // When: the engine materializes the coordinate's three slices.
    const auto weights = engine::materialize_neuron_reset_weights(
        model, row.seed, row.block_number, row.intermediate_index,
        row.generation);
    // Then: every slice carries exactly the oracle's binary32 bits.
    expect(same_bits(weights.up_projection_row, row.up_projection_row),
           "up-projection row differs from the oracle");
    expect(same_bits(weights.gate_projection_row, row.gate_projection_row),
           "gate-projection row differs from the oracle");
    expect(
        same_bits(weights.down_projection_column, row.down_projection_column),
        "down-projection column differs from the oracle");
  }
}

TEST_CASE("Should refuse before allocation when a reset coordinate or "
          "generation is outside its bound") {
  struct BoundRow final {
    std::string_view case_id;
    std::uint64_t block_number;
    std::uint64_t intermediate_index;
    std::uint32_t generation;
  };
  const auto model = reset_model();
  for (const BoundRow &row : {BoundRow{.case_id = "block_outside_model",
                                       .block_number = 2U,
                                       .intermediate_index = 0U,
                                       .generation = 1U},
                              BoundRow{.case_id = "intermediate_outside_model",
                                       .block_number = 0U,
                                       .intermediate_index = 3U,
                                       .generation = 1U},
                              BoundRow{.case_id = "generation_zero",
                                       .block_number = 0U,
                                       .intermediate_index = 0U,
                                       .generation = 0U},
                              BoundRow{.case_id = "generation_past_domain",
                                       .block_number = 0U,
                                       .intermediate_index = 0U,
                                       .generation = 30'023'998U}}) {
    CAPTURE(row.case_id);
    // Given: one coordinate or generation outside its bound.
    // When: support::expect_engine_error exercises the stated case inputs.
    // Then: the typed plan refusal precedes any material.
    support::expect_engine_error(
        [&] {
          static_cast<void>(engine::materialize_neuron_reset_weights(
              model, 7U, row.block_number, row.intermediate_index,
              row.generation));
        },
        engine::EngineErrorCode::parameter_plan_mismatch,
        "an out-of-bound reset coordinate or generation was materialized");
  }
}

} // namespace
