#include "doctest/doctest.h"

#include "forward_process_test_support.hpp"

using namespace kamerton::hip::runner::forward_process_test_support;

namespace {

TEST_CASE("Should publish repeatable forward outputs when the admitted BF16 "
          "dtype and optional loss reach the executable") {
  // Given: explicit authenticated parameters/input and independently encoded
  // target words.
  for (const std::string_view loss :
       {"", "mean_squared_error", "softmax_cross_entropy"}) {
    CAPTURE(loss);
    const auto inputs = inputs_for(true, loss);
    const auto request = request_json(true, loss, inputs);
    const auto directory = case_directory();
    const auto repeat_directory = case_directory();
    retain_request(directory, request, inputs);
    retain_request(repeat_directory, request, inputs);
    // When: two distinct ordinary executables perform no-cache prediction.
    expect(run_executable(directory) == 0, "ordinary forward process failed");
    expect(run_executable(repeat_directory) == 0,
           "repeat forward process failed");
    // Then: published outputs have the declared dtype, shape, finite values,
    // report SHA-256 binding, and bitwise repeatability across runs.
    const auto output_bytes = ::kamerton::artifacts::read_bounded_file(
        directory / "outputs/output", budget.maximum_file_bytes);
    const auto repeat_output_bytes = ::kamerton::artifacts::read_bounded_file(
        repeat_directory / "outputs/output", budget.maximum_file_bytes);
    expect(output_bytes == repeat_output_bytes,
           "ordinary forward process output did not repeat bitwise");
    const auto output = pack::read_tensor_pack(
        output_bytes, pack::hash_tensor_pack(output_bytes), budget);
    expect(output.records().size() == 1U, "forward output inventory changed");
    const std::array<std::uint64_t, 2U> output_shape{1U, 2U};
    expect_finite_tensor_record(output.records().front(), "output",
                                data::ElementDataType::bfloat16, output_shape,
                                "forward output record is malformed");
    const auto report = native::text(::kamerton::artifacts::read_bounded_file(
        directory / "outputs/report.json", 65536U));
    expect(report.contains("\"sha256\":\"" +
                           pack::hash_tensor_pack(output_bytes) + "\""),
           "report does not bind the published output bytes");
    expect(report.contains("\"snapshots\":[]") &&
               !std::filesystem::exists(directory / "outputs/activation_cache"),
           "output-only process invented snapshot evidence");
    if (!loss.empty()) {
      const auto loss_bytes = ::kamerton::artifacts::read_bounded_file(
          directory / "outputs/loss", budget.maximum_file_bytes);
      const auto repeat_loss_bytes = ::kamerton::artifacts::read_bounded_file(
          repeat_directory / "outputs/loss", budget.maximum_file_bytes);
      expect(loss_bytes == repeat_loss_bytes,
             "ordinary forward loss did not repeat bitwise");
      const auto observed = pack::read_tensor_pack(
          loss_bytes, pack::hash_tensor_pack(loss_bytes), budget);
      expect(observed.records().size() == 1U, "forward loss inventory differs");
      expect_finite_tensor_record(observed.records().front(), "loss",
                                  data::ElementDataType::binary32, {},
                                  "forward loss record is malformed");
    }
  }
}

TEST_CASE("Should publish no forward artifacts when authentication or "
          "target-loss pairing fails") {
  // Given: independently mutated exact requests, never replacement expected
  // outputs.
  for (const std::string_view mutation :
       {"digest", "missing_target", "producer"}) {
    CAPTURE(mutation);
    auto inputs = inputs_for(true, "mean_squared_error");
    if (mutation == "missing_target") {
      inputs.pop_back();
    } else if (mutation == "producer") {
      const ::kamerton::contracts::protocol::OutputDeclaration producer(
          "parameter_state_report", "kamerton:engine_protocol:1.0",
          "application/json", "producer.json");
      inputs.emplace_back(producer, support::bytes("{}"));
    }
    auto request = request_json(true, "mean_squared_error", inputs);
    int expected_exit = 2;
    if (mutation == "digest") {
      native::replace_once(request, inputs.front().reference().sha256(),
                           std::string(64U, '0'));
      expected_exit = 4;
    } else if (mutation == "producer") {
      expected_exit = 4;
    }
    const auto directory = case_directory();
    retain_request(directory, request, inputs);
    // When: the actual process reaches authentication/admission.
    expect(run_executable(directory) == expected_exit,
           "forward failure taxonomy changed");
    // Then: no ordinary output is committed and no optional evidence silently
    // activates.
    const auto report = native::text(::kamerton::artifacts::read_bounded_file(
        directory / "outputs/report.json", 65536U));
    expect(report.contains("\"outputs\":[]") &&
               !std::filesystem::exists(directory / "outputs/output") &&
               !std::filesystem::exists(directory / "outputs/loss"),
           "failed forward exposed ordinary artifacts");
  }
}

TEST_CASE("Should reject typed tensor defects when ordinary forward "
          "authenticates original source bytes") {
  // Given: complete, freshly SHA-bound artifacts with a semantic or structural
  // defect.
  for (const std::string_view mutation :
       {"input_dtype", "input_infinite", "target_infinite", "class_range",
        "tensor_crc"}) {
    CAPTURE(mutation);
    const std::string_view loss = mutation == "class_range"
                                      ? "softmax_cross_entropy"
                                      : "mean_squared_error";
    auto inputs = inputs_for(true, loss);
    int expected_exit = 2;
    if (mutation == "input_dtype") {
      const std::array<std::uint32_t, graph::default_input_width> words{
          1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
      inputs[1U] = u32_input("input", words, {1U, graph::default_input_width});
    } else if (mutation == "class_range") {
      const std::array<std::uint32_t, 1U> words{2U};
      inputs[2U] = u32_input("target", words, {1U});
    } else if (mutation == "tensor_crc") {
      process::corrupt_tensor_last_byte(inputs, "input");
      expected_exit = 4;
    } else {
      const std::string name =
          mutation == "input_infinite" ? "input" : "target";
      const std::size_t index = mutation == "input_infinite" ? 1U : 2U;
      const std::size_t width = mutation == "input_infinite"
                                    ? graph::default_input_width
                                    : graph::default_output_width;
      inputs[index] = nonfinite_f32_input(name, width);
      expected_exit = 3;
    }
    const auto directory = case_directory();
    retain_request(directory, request_json(true, loss, inputs), inputs);
    // When: the real executable consumes the same authenticated artifact bytes.
    expect(run_executable(directory) == expected_exit,
           "typed tensor refusal class changed");
    // Then: semantic defects are usage, nonfinite values are execution,
    // malformed TensorPack is format.
    const auto report = native::text(::kamerton::artifacts::read_bounded_file(
        directory / "outputs/report.json", 65536U));
    expect(report.contains("\"exit_code\":" + std::to_string(expected_exit)) &&
               report.contains("\"outputs\":[]") &&
               !std::filesystem::exists(directory / "outputs/output"),
           "typed tensor failure published ordinary output or mismatched its "
           "exit");
  }
}

TEST_CASE("Should publish exact HIP output and loss when ordinary device "
          "forward consumes authenticated inputs") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const std::string_view loss :
       {"", "mean_squared_error", "softmax_cross_entropy"}) {
    CAPTURE(loss);
    const auto fixture = graph::exact_graph_fixture(loss);
    const std::array<data::BFloat16, 2U> expected_output{
        data::BFloat16::from_bits(static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(fixture.expected_output[0U]) >> 16U)),
        data::BFloat16::from_bits(static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(fixture.expected_output[1U]) >> 16U)),
    };
    std::optional<std::vector<std::byte>> previous;
    for (unsigned int repetition = 0U; repetition < 2U; ++repetition) {
      CAPTURE(repetition);
      const auto directory = case_directory();
      retain_request(directory,
                     graph::on_device(graph::graph_request(
                         loss, fixture.inputs, fixture.graph_configuration)),
                     fixture.inputs);
      // When: the newly built ordinary executable authenticates and runs its
      // HIP no-cache route.
      expect(run_executable(directory) == 0, "ordinary HIP process failed");
      const auto bytes = ::kamerton::artifacts::read_bounded_file(
          directory / "outputs/output", budget.maximum_file_bytes);
      const auto output =
          pack::read_tensor_pack(bytes, pack::hash_tensor_pack(bytes), budget);
      // Then: exact independently encoded storage, repeat bytes and no invented
      // snapshot.
      expect(
          output.records().size() == 1U &&
              output.records().front() ==
                  record<data::BFloat16>("output", expected_output, {1U, 2U}),
          "ordinary HIP output KAT differs");
      if (previous.has_value()) {
        expect(bytes == *previous, "ordinary HIP repeated output bytes differ");
      }
      previous = bytes;
      const auto report = native::text(::kamerton::artifacts::read_bounded_file(
          directory / "outputs/report.json", 65536U));
      expect(report.contains("\"backend_id\":\"rocm_hip\"") &&
                 report.contains("\"provider_id\":\"hipblaslt\"") &&
                 report.contains("\"sha256\":\"" +
                                 pack::hash_tensor_pack(bytes) + "\"") &&
                 report.contains("\"snapshots\":[]"),
             "ordinary HIP report identity changed");
      expect(!std::filesystem::exists(directory / "outputs/activation_cache"),
             "ordinary HIP retained a public cache");
      if (!loss.empty()) {
        const auto loss_bytes = ::kamerton::artifacts::read_bounded_file(
            directory / "outputs/loss", budget.maximum_file_bytes);
        const auto observed = pack::read_tensor_pack(
            loss_bytes, pack::hash_tensor_pack(loss_bytes), budget);
        const std::array expected_loss{fixture.expected_loss};
        expect(observed.records().size() == 1U &&
                   observed.records().front() ==
                       record<float>("loss", expected_loss, {}),
               "ordinary HIP loss KAT differs");
      }
    }
  }
}

} // namespace
