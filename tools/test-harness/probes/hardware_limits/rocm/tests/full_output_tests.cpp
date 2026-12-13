#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "roof_probe/command_line.hpp"
#include "roof_probe/errors.hpp"
#include "roof_probe/full_output.hpp"
#include "roof_probe/sha256.hpp"
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace kamerton::roof_probe {
namespace {

TEST_CASE("Should reject corrupt samples when complete output is checked") {
  for (const std::string format : {"fp32", "bf16"}) {
    CAPTURE(format);
    // Given: a full expected result and poisoned/no-op, interior-corrupt and
    // shortened outputs.
    const ProbeSettings settings{8, 1, 1, 1, {3, 5, 257}, 64, "bf16", format};
    const auto expected = expected_compute_output(settings);
    REQUIRE_MESSAGE(require_complete_output(expected, expected) ==
                        sha256_bytes(expected),
                    "complete expected output must reproduce its digest");
    auto corrupted = expected;
    corrupted[corrupted.size() / 2] ^= std::byte{1};
    const std::vector<std::pair<std::string, std::vector<std::byte>>>
        invalid_cases{
            {"interior-corruption", corrupted},
            {"poisoned-no-op", poisoned_compute_output(settings)},
            {"short-output",
             std::vector<std::byte>(expected.begin(), expected.end() - 1)}};
    for (const auto &[case_id, invalid] : invalid_cases) {
      CAPTURE(case_id);
      bool rejected = false;
      // When: the actual full-output verification routine checks each invalid
      // extent/payload.
      try {
        static_cast<void>(require_complete_output(invalid, expected));
      } catch (const ProbeError &) {
        rejected = true;
      }
      // Then: no preserved sentinel or unmodified endpoint can admit a
      // corrupted sample.
      REQUIRE_MESSAGE(
          rejected, "every output byte and its exact extent must be verified");
    }
  }
}

TEST_CASE("Should admit only exact formats when native options are parsed") {
  // Given: the same native argument parser used by physical acquisition.
  for (const std::string operand : {"fp32", "bf16"}) {
    for (const std::string output : {"fp32", "bf16"}) {
      CAPTURE(operand);
      CAPTURE(output);
      std::vector<std::string> words = {
          "probe",
          "--repository-root",
          std::filesystem::current_path().string(),
          "--report",
          "unwritten.json",
          "--evidence-root",
          ".",
          "--session-id",
          "host-only",
          "--operand-format",
          operand,
          "--output-format",
          output};
      std::vector<char *> arguments;
      for (auto &word : words) {
        arguments.push_back(word.data());
      }
      // When: the real closed native option parser admits the requested
      // operand/store pair.
      bool refused = false;
      try {
        const auto parsed = parse_command_line(
            static_cast<int>(arguments.size()), arguments.data());
        REQUIRE_MESSAGE((parsed.has_value() &&
                         parsed->settings.operand_format == operand &&
                         parsed->settings.output_format == output),
                        "actual requested formats must never be substituted");
      } catch (const CommandLineError &) {
        refused = true;
      }
      // Then: the unsupported narrowing of an FP32 matrix route refuses, rather
      // than falling back.
      REQUIRE_MESSAGE(
          (refused == (operand == "fp32" && output == "bf16")),
          "unsupported format combinations must refuse without a fallback");
    }
  }
}
} // namespace
} // namespace kamerton::roof_probe
