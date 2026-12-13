#include "doctest/doctest.h"

#include "forward_process_test_support.hpp"

using namespace kamerton::hip::runner::forward_process_test_support;

namespace {

TEST_CASE("Should retain exact backward words and source-target provenance "
          "when an 8-wide graph has an independent derivative") {
  // Given: x=0, identity input/output weights, unit scales, one zero-weight
  // residual branch, bias=3, epsilon=1 at hipBLASLt-admitted width 8. MSE
  // target is exactly 1 after the declared compute-dtype store.
  // Thus loss=(3-1)^2=4, dX=dbias=4/8=0.5 and every weight/scale derivative
  // is zero.
  for (const bool bf16 : {true}) {
    CAPTURE(bf16);
    const auto inputs = exact_backward_inputs(bf16);
    auto request = backward_request(bf16, "mean_squared_error", inputs);
    native::replace_once(request, "\"block_count\":2", "\"block_count\":1");
    native::replace_once(request, "\"intermediate_width\":16",
                         "\"intermediate_width\":8");
    native::replace_once(request, "\"output_width\":2", "\"output_width\":8");
    native::replace_once(request, "\"rms_epsilon\":9.5367431640625e-7",
                         "\"rms_epsilon\":1");
    const auto directory = case_directory();
    retain_request(directory, request, inputs);
    // When: the ordinary GPU executable produces both required artifacts.
    expect(run_executable(directory, "backward") == 0,
           "exact scalar backward failed");
    // Then: independently derived words and physical extents are unchanged;
    // metadata binds original source artifacts and the actual compiled image.
    expect_exact_backward_words(directory, bf16);
    expect_snapshot_bindings(
        directory,
        ::kamerton::contracts::protocol::parse_request(support::bytes(request)),
        inputs);
  }
}

TEST_CASE("Should publish the complete GPU backward composition when each "
          "dtype and loss reaches the executable") {
  // Given: independently encoded input/target bytes and a current graph.
  for (const bool bf16 : {true}) {
    for (const std::string_view loss :
         {"mean_squared_error", "softmax_cross_entropy"}) {
      CAPTURE(bf16);
      CAPTURE(loss);
      const auto inputs = inputs_for(bf16, loss);
      const auto directory = case_directory();
      const auto repeat_directory = case_directory();
      const auto request = backward_request(bf16, loss, inputs);
      retain_request(directory, request, inputs);
      retain_request(repeat_directory, request, inputs);
      // When: two independent ordinary GPU processes execute the same phase.
      expect(run_executable(directory, "backward") == 0,
             "ordinary backward process failed");
      expect(run_executable(repeat_directory, "backward") == 0,
             "repeat backward process failed");
      // Then: loss, typed input-gradient, and every primary gradient carry the
      // declared finite inventory and repeat bit-for-bit across runs.
      expect_complete_backward_outputs(directory, bf16, loss);
      for (const auto *name : {"backward_output", "gradient_snapshot"}) {
        expect(::kamerton::artifacts::read_bounded_file(
                   directory / "outputs" / name, budget.maximum_file_bytes) ==
                   ::kamerton::artifacts::read_bounded_file(
                       repeat_directory / "outputs" / name,
                       budget.maximum_file_bytes),
               "ordinary GPU backward artifact did not repeat bitwise");
      }
      expect(!std::filesystem::exists(directory / "outputs/activation_cache"),
             "backward invented an optional cache artifact");
    }
  }
}

TEST_CASE("Should publish no backward artifacts when authenticated inputs fail "
          "admission or optional diagnostics are unsupported") {
  // Given: exact role mutations; no malformed request is replaced with a bare
  // graph.
  for (const std::string_view mutation :
       {"digest", "missing_target", "producer", "diagnostic", "crc",
        "class_range", "nonfinite"}) {
    CAPTURE(mutation);
    const std::string_view loss = mutation == "class_range"
                                      ? "softmax_cross_entropy"
                                      : "mean_squared_error";
    auto inputs = inputs_for(true, loss);
    int expected_exit = 2;
    if (mutation == "missing_target") {
      inputs.pop_back();
    } else if (mutation == "producer" || mutation == "diagnostic") {
      const ::kamerton::contracts::protocol::OutputDeclaration declaration(
          mutation == "producer" ? "parameter_state_report"
                                 : "diagnostic_capture_selection",
          "kamerton:engine_protocol:1.0", "application/json", "optional.json");
      inputs.emplace_back(declaration, support::bytes("{}"));
      expected_exit = mutation == "producer" ? 4 : 1;
    } else if (mutation == "crc") {
      process::corrupt_tensor_last_byte(inputs, "input");
      expected_exit = 4;
    } else if (mutation == "class_range") {
      const std::array<std::uint32_t, 1U> words{2U};
      inputs[2U] = u32_input("target", words, {1U});
    } else if (mutation == "nonfinite") {
      inputs[1U] = nonfinite_f32_input("input");
      expected_exit = 3;
    }
    auto request = backward_request(true, loss, inputs);
    if (mutation == "digest") {
      native::replace_once(request, inputs.front().reference().sha256(),
                           std::string(64U, '0'));
      expected_exit = 4;
    }
    const auto directory = case_directory();
    retain_request(directory, request, inputs);
    // When: the ordinary executable admits/authenticates the request.
    expect(run_executable(directory, "backward") == expected_exit,
           "backward failure taxonomy changed");
    // Then: neither output nor snapshot evidence escapes a failed transaction.
    const auto report = native::text(::kamerton::artifacts::read_bounded_file(
        directory / "outputs/report.json", 65536U));
    expect(
        report.contains("\"outputs\":[]") &&
            report.contains("\"snapshots\":[]") &&
            !std::filesystem::exists(directory / "outputs/backward_output") &&
            !std::filesystem::exists(directory / "outputs/gradient_snapshot"),
        "failed backward published artifacts");
  }
}

} // namespace
