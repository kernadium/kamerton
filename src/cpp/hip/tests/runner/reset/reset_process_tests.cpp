#include "doctest/doctest.h"

#include "reset_process_test_support.hpp"

using namespace kamerton::hip::runner::reset_process_test_support;

namespace {

TEST_CASE("Should publish the oracle material and a decision-exact event when "
          "an ordinary reset consumes the initial state") {
  // Oracle bits: harness reset_material_oracle.py (independent PRNG-001
  // implementation, equal to the canonical reference) for seed 7, block 1,
  // intermediate 2, generation 1 of the width-two model.
  constexpr std::array<std::uint32_t, 6U> oracle{0xbe1591c5U, 0x3e721fc4U,
                                                 0xbe03121eU, 0x3da97483U,
                                                 0x3ec3815bU, 0xbdde2620U};
  const std::array rows{
      ResetRow{.row = {.bf16 = true,
                       .loss = "mean_squared_error",
                       .optimizer = "adamw32",
                       .width = 2U},
               .coordinates = {{.block_number = 1U, .intermediate_index = 2U}},
               .oracle = oracle},
      ResetRow{.row = {.bf16 = true,
                       .loss = "mean_squared_error",
                       .optimizer = "hybrid_blockwise_adamw8bit",
                       .width = 64U},
               .coordinates = {{.block_number = 0U, .intermediate_index = 5U},
                               {.block_number = 1U, .intermediate_index = 64U}},
               .oracle = std::nullopt}};
  for (const auto &reset_row : rows) {
    const auto &row = reset_row.row;
    CAPTURE(row.bf16);
    CAPTURE(row.optimizer);
    // Given: the authenticated initial state and one request-local selection.
    const auto fixture =
        reset::reset_fixture(row, reset::selection_json(reset_row.coordinates));
    const auto configuration = native::admit_payload(fixture.configuration);
    const auto &model = configuration.model_configuration();
    const auto input = [&](std::string_view name) -> const auto & {
      return training::named(fixture.inputs, name);
    };
    // When: a distinct ordinary executable applies the reset.
    const auto directory = run_reset(fixture, row.bf16);
    // Then: the selected slices carry the engine's PRNG-001 material (the
    // pinned oracle bits where retained) and nothing else changed.
    const auto before =
        engine::load_parameters(configuration, input("parameters").bytes(),
                                input("parameters").reference().sha256());
    const auto next_bytes = published(directory, "next_parameters");
    const auto after =
        engine::load_parameters(configuration, next_bytes,
                                kamerton::cryptography::sha256_hex(next_bytes));
    EventSources sources{
        .request_sha256 =
            ::kamerton::contracts::protocol::parse_request(
                support::bytes(reset::reset_request(fixture, row.bf16)))
                .sha256(),
        .initialization_sha256 = kamerton::cryptography::sha256_hex(
            input("initialization_record").bytes()),
        .optimizer_variant = std::string(row.optimizer),
        .pre_generation = text(
            member(json::parse_protocol_json(input("optimizer_state").bytes()),
                   "parameter_generation_id")),
        .pre_ledger_sha256 = input("neuron_reset_ledger").reference().sha256(),
        .post_ledger_sha256 = kamerton::cryptography::sha256_hex(
            published(directory, "next_neuron_reset_ledger")),
        .coordinates = reset_row.coordinates,
        .slices = {}};
    for (const auto &coordinate : reset_row.coordinates) {
      auto slices =
          selected_slices(after.parameter_registry(), model, coordinate);
      expect(same_weights(slices, engine::materialize_neuron_reset_weights(
                                      model, 7U, coordinate.block_number,
                                      coordinate.intermediate_index, 1U)),
             "published slice differs from the engine's reset material");
      sources.slices.push_back(std::move(slices));
    }
    const std::optional<std::array<std::uint32_t, 6U>> oracle_bits =
        reset_row.oracle;
    if (oracle_bits.has_value()) {
      const auto observed = bits_of(sources.slices.front());
      expect(observed == *oracle_bits,
             "published slice differs from the independent oracle bits");
    }
    expect_untouched(before.parameter_registry(), after.parameter_registry(),
                     model, reset_row.coordinates);
    // The ledger records generation 1 for exactly the selected coordinates.
    std::string entries;
    for (const auto &coordinate : reset_row.coordinates) {
      entries += (entries.empty() ? "" : ",") +
                 std::string(R"({"block_number":")") +
                 std::to_string(coordinate.block_number) +
                 R"(","intermediate_index":")" +
                 std::to_string(coordinate.intermediate_index) +
                 R"(","neuron_reset_generation":1})";
    }
    expect(
        published(directory, "next_neuron_reset_ledger") ==
            support::bytes(
                R"({"initialization_event_identity_sha256":")" +
                sources.initialization_sha256 +
                R"(","neuron_reset_generation_entries":[)" + entries +
                R"(],"schema":"kamerton.neuron-reset-generation-ledger/v1"})"),
        "next ledger does not advance exactly the selected coordinates");
    const auto event_bytes = published(directory, "neuron_reset_event");
    expect_decision_event(event_bytes, sources, model);
    // The published descriptor owns the event's post generation and the
    // request configuration; the report names no update and the source state.
    const auto event = json::parse_protocol_json(event_bytes);
    const auto descriptor =
        json::parse_protocol_json(published(directory, "next_optimizer_state"));
    expect(text(member(descriptor, "parameter_generation_id")) ==
                   text(member(event, "post_parameter_generation_id")) &&
               text(member(descriptor, "configuration_sha256")) ==
                   kamerton::cryptography::sha256_hex(
                       support::bytes(fixture.configuration)),
           "next descriptor does not own the post-reset generation");
    const auto report =
        json::parse_protocol_json(::kamerton::artifacts::read_bounded_file(
            directory / "outputs/report.json", maximum_artifact_bytes));
    const auto &provenance = member(report, "provenance");
    expect(json::is_null(member(provenance, "update_evidence")) &&
               text(member(provenance, "source_state_configuration_sha256")) ==
                   kamerton::cryptography::sha256_hex(
                       support::bytes(fixture.configuration)) &&
               text(member(report, "request_sha256")) == sources.request_sha256,
           "reset report provenance differs from PROTOCOL-001");
  }
}

TEST_CASE("Should publish byte-identical reset results when the native and "
          "process routes execute one request") {
  // Given: one reset request and its authenticated inputs.
  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 2U};
  const std::array coordinates{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 1U},
      reset::Coordinate{.block_number = 1U, .intermediate_index = 0U}};
  const auto fixture =
      reset::reset_fixture(row, reset::selection_json(coordinates));
  const auto request = ::kamerton::contracts::protocol::parse_request(
      support::bytes(reset::reset_request(fixture, row.bf16)));
  // When: the same request runs in process and through the executable.
  const auto result = runner::execute_request(request, fixture.inputs);
  const auto directory = run_reset(fixture, row.bf16);
  // Then: the report and all five outputs agree byte for byte.
  expect(result.exit_code() == 0U && result.outputs().size() == 5U,
         "native reset failed");
  expect(std::ranges::equal(
             result.report_bytes(),
             ::kamerton::artifacts::read_bounded_file(
                 directory / "outputs/report.json", maximum_artifact_bytes)),
         "native and process reset reports differ");
  for (const auto &output : result.outputs()) {
    CAPTURE(output.reference().name());
    expect(std::ranges::equal(output.bytes(),
                              published(directory, output.reference().name())),
           "native and process reset outputs differ");
  }
}

} // namespace
