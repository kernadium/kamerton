#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "process_test_support.hpp"

namespace {

namespace process = ::kamerton::test::process;

constexpr std::string_view dump_env_verb = "dump-env";
constexpr std::string_view noise_variable = "KAMERTON_TEST_NOISE";

class ScopedEnvironmentVariable final {
public:
  ScopedEnvironmentVariable(std::string name, std::optional<std::string> value)
      : name_(std::move(name)) {
    if (const char *const existing = std::getenv(name_.c_str());
        existing != nullptr) {
      previous_ = std::string(existing);
    }
    if (value.has_value()) {
      process::require(::setenv(name_.c_str(), value->c_str(), 1) == 0,
                       "cannot set parent environment variable");
    } else {
      process::require(::unsetenv(name_.c_str()) == 0,
                       "cannot unset parent environment variable");
    }
  }

  ScopedEnvironmentVariable(const ScopedEnvironmentVariable &) = delete;
  ScopedEnvironmentVariable &
  operator=(const ScopedEnvironmentVariable &) = delete;
  ScopedEnvironmentVariable(ScopedEnvironmentVariable &&) = delete;
  ScopedEnvironmentVariable &operator=(ScopedEnvironmentVariable &&) = delete;

  ~ScopedEnvironmentVariable() {
    if (previous_.has_value()) {
      static_cast<void>(::setenv(name_.c_str(), previous_->c_str(), 1));
    } else {
      static_cast<void>(::unsetenv(name_.c_str()));
    }
  }

private:
  std::string name_;
  std::optional<std::string> previous_;
};

[[nodiscard]] int dump_child_environment(std::string_view report_argument) {
  std::ifstream input("/proc/self/environ", std::ios::binary);
  if (!input.is_open()) {
    return 4;
  }
  const std::string raw{std::istreambuf_iterator<char>(input),
                        std::istreambuf_iterator<char>()};
  if (input.bad()) {
    return 4;
  }
  const std::filesystem::path report_path(report_argument);
  if (report_path.has_parent_path()) {
    std::filesystem::create_directories(report_path.parent_path());
  }
  std::ofstream output(report_path, std::ios::binary | std::ios::noreplace);
  if (!output.is_open()) {
    return 4;
  }
  if (!raw.empty()) {
    output.write(raw.data(), static_cast<std::streamsize>(raw.size()));
  }
  output.close();
  return output ? 0 : 4;
}

[[nodiscard]] std::vector<std::string>
read_captured_environment(const std::filesystem::path &directory) {
  const auto bytes = ::kamerton::artifacts::read_bounded_file(
      directory / "outputs" / "report.json", 65536U);
  std::vector<std::string> entries;
  std::string current;
  for (const std::byte value : bytes) {
    if (value == std::byte{0U}) {
      entries.push_back(std::move(current));
      current.clear();
    } else {
      current.push_back(std::to_integer<char>(value));
    }
  }
  if (!current.empty()) {
    entries.push_back(std::move(current));
  }
  std::ranges::sort(entries);
  return entries;
}

TEST_CASE("Should forward empty parent GPU-visibility masks and strip ambient "
          "noise when run_executable spawns a child") {
  // Given: all four GPU-visibility variables set to empty strings alongside an
  // unrelated ambient parent variable.
  const ScopedEnvironmentVariable cuda("CUDA_VISIBLE_DEVICES", "");
  const ScopedEnvironmentVariable hip("HIP_VISIBLE_DEVICES", "");
  const ScopedEnvironmentVariable rocr("ROCR_VISIBLE_DEVICES", "");
  const ScopedEnvironmentVariable ordinal("GPU_DEVICE_ORDINAL", "");
  const ScopedEnvironmentVariable noise(std::string(noise_variable), "leak");
  const auto directory = process::case_directory("env-forward");
  // When: run_executable spawns a real isolated child with no explicit
  // overrides.
  const int exit_code = process::run_executable(directory, dump_env_verb);
  // Then: all four GPU-visibility masks arrive set to empty strings and
  // ambient noise stays stripped.
  REQUIRE(exit_code == 0);
  const auto observed = read_captured_environment(directory);
  const std::vector<std::string> expected{
      "CUDA_VISIBLE_DEVICES=",
      "GPU_DEVICE_ORDINAL=",
      "HIP_VISIBLE_DEVICES=",
      "ROCR_VISIBLE_DEVICES=",
  };
  CHECK(observed == expected);
}

TEST_CASE("Should prefer explicit caller overrides without duplication when "
          "parent GPU-visibility masks are set") {
  // Given: parent GPU-visibility masks plus ambient noise, and explicit caller
  // overrides replacing one empty mask and one non-empty mask.
  const ScopedEnvironmentVariable cuda("CUDA_VISIBLE_DEVICES", "");
  const ScopedEnvironmentVariable hip("HIP_VISIBLE_DEVICES", "");
  const ScopedEnvironmentVariable rocr("ROCR_VISIBLE_DEVICES", "0");
  const ScopedEnvironmentVariable ordinal("GPU_DEVICE_ORDINAL", "0");
  const ScopedEnvironmentVariable noise(std::string(noise_variable), "leak");
  const std::array<std::string, 2U> overrides{
      "HIP_VISIBLE_DEVICES=-1",
      "ROCR_VISIBLE_DEVICES=",
  };
  const auto directory = process::case_directory("env-override");
  // When: run_executable spawns a real isolated child with explicit overrides.
  const int exit_code =
      process::run_executable(directory, dump_env_verb, overrides);
  // Then: explicit overrides take precedence without duplicate entries, the
  // remaining empty and non-empty masks stay forwarded, and ambient noise stays
  // stripped.
  REQUIRE(exit_code == 0);
  const auto observed = read_captured_environment(directory);
  const std::vector<std::string> expected{
      "CUDA_VISIBLE_DEVICES=",
      "GPU_DEVICE_ORDINAL=0",
      "HIP_VISIBLE_DEVICES=-1",
      "ROCR_VISIBLE_DEVICES=",
  };
  CHECK(observed == expected);
}

TEST_CASE("Should leave unset GPU-visibility masks absent and strip ambient "
          "noise when parent hides no GPU") {
  // Given: all four GPU-visibility variables unset in the parent while an
  // unrelated ambient variable is set.
  const ScopedEnvironmentVariable cuda("CUDA_VISIBLE_DEVICES", std::nullopt);
  const ScopedEnvironmentVariable hip("HIP_VISIBLE_DEVICES", std::nullopt);
  const ScopedEnvironmentVariable rocr("ROCR_VISIBLE_DEVICES", std::nullopt);
  const ScopedEnvironmentVariable ordinal("GPU_DEVICE_ORDINAL", std::nullopt);
  const ScopedEnvironmentVariable noise(std::string(noise_variable), "leak");
  const auto directory = process::case_directory("env-unset");
  // When: run_executable spawns a real isolated child with no explicit
  // overrides.
  const int exit_code = process::run_executable(directory, dump_env_verb);
  // Then: unset GPU-visibility variables stay absent rather than becoming
  // empty strings, and ambient noise stays stripped.
  REQUIRE(exit_code == 0);
  CHECK(read_captured_environment(directory).empty());
}

} // namespace

int main(int argc, char **argv) {
  if (const auto parsed = kamerton::runner::parse_process_arguments(argc, argv);
      parsed.has_value() &&
      kamerton::runner::is_ordinary_process_arguments(parsed->arguments) &&
      parsed->arguments[0U] == dump_env_verb) {
    return dump_child_environment(parsed->arguments[4U]);
  }
  return doctest::Context(argc, argv).run();
}
