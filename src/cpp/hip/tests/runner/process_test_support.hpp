#pragma once

#include "../../../test/process_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../engine/engine_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

/** Real ordinary-executable process fixtures shared by the forward, backward
 * and train-step process tests: exclusive case directories, a spawn with an
 * isolated environment that preserves only parent GPU-visibility masks and
 * explicit overrides, captured stdout, and a bounded exit wait. */
namespace kamerton::hip::runner::process_test_support {

inline constexpr tensorpack::ResourceBudget budget{
    .maximum_file_bytes = 65536U,
    .maximum_tensor_count = 32U,
    .maximum_total_payload_bytes = 32768U};

using ::kamerton::test::process::case_directory;
using ::kamerton::test::process::write_fixture;

/** Runs the ordinary HIP executable in an isolated environment. */
[[nodiscard]] inline int
run_executable(const std::filesystem::path &directory,
               std::string_view verb = "forward",
               std::span<const std::string> environment = {},
               std::string_view report = "outputs/report.json",
               std::chrono::seconds exit_bound =
                   ::kamerton::test::process::process_exit_bound) {
  return ::kamerton::test::process::run_executable(directory, verb, environment,
                                                   report, exit_bound);
}

template <typename Element>
[[nodiscard]] tensorpack::TensorRecord
record(std::string name, std::span<const Element> values,
       std::vector<std::uint64_t> shape) {
  std::vector<std::byte> bytes;
  for (const auto value : values) {
    std::uint32_t word = 0U;
    if constexpr (std::is_same_v<Element, dtypes::BFloat16>) {
      word = value.bits();
    } else {
      word = std::bit_cast<std::uint32_t>(value);
    }
    for (std::size_t index = 0U; index < sizeof(Element); ++index) {
      bytes.push_back(static_cast<std::byte>((word >> (index * 8U)) & 0xffU));
    }
  }
  constexpr auto dtype = [] {
    if constexpr (std::is_same_v<Element, dtypes::BFloat16>) {
      return dtypes::ElementDataType::bfloat16;
    } else if constexpr (std::is_same_v<Element, float>) {
      return dtypes::ElementDataType::binary32;
    } else {
      return dtypes::ElementDataType::unsigned32;
    }
  }();
  return tensorpack::TensorRecord(std::move(name), dtype, std::move(shape),
                                  std::move(bytes));
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
tensor_input(const std::string &name, std::vector<std::byte> bytes) {
  const ::kamerton::contracts::protocol::OutputDeclaration declaration(
      name, "kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1",
      name + ".tpk");
  return ::kamerton::artifacts::ArtifactPayload(declaration, std::move(bytes));
}

[[nodiscard]] inline tensorpack::TensorPack
output_pack(const std::filesystem::path &directory, std::string_view name) {
  const auto bytes = ::kamerton::artifacts::read_bounded_file(
      directory / "outputs" / name, budget.maximum_file_bytes);
  return tensorpack::read_tensor_pack(
      bytes, tensorpack::hash_tensor_pack(bytes), budget);
}

inline constexpr std::uint64_t maximum_artifact_bytes =
    16ULL * 1024ULL * 1024ULL;

[[nodiscard]] inline std::vector<std::byte>
published(const std::filesystem::path &directory, std::string_view name) {
  return ::kamerton::test::process::published_bytes(directory, name,
                                                    maximum_artifact_bytes);
}

[[nodiscard]] inline std::vector<std::byte>
copy_bytes(std::span<const std::byte> source) {
  return std::vector<std::byte>(source.begin(), source.end());
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
json_input(const std::string &name, std::string_view contract,
           std::vector<std::byte> bytes) {
  const ::kamerton::contracts::protocol::OutputDeclaration declaration(
      name, std::string(contract), "application/json", name + ".json");
  return ::kamerton::artifacts::ArtifactPayload(declaration, std::move(bytes));
}

[[nodiscard]] inline const ::kamerton::artifacts::ArtifactPayload &
named_input(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
            std::string_view name) {
  for (const auto &input : inputs) {
    if (input.reference().name() == name) {
      return input;
    }
  }
  throw std::runtime_error("fixture has no input " + std::string(name));
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
relocate_input(const ::kamerton::artifacts::ArtifactPayload &source,
               std::string_view role) {
  const auto &reference = source.reference();
  return {::kamerton::contracts::protocol::OutputDeclaration(
              std::string(role), reference.contract_id(),
              reference.media_type(), std::string(role) + ".input"),
          copy_bytes(source.bytes())};
}

inline void
replace_input(std::vector<::kamerton::artifacts::ArtifactPayload> &inputs,
              ::kamerton::artifacts::ArtifactPayload replacement,
              std::string_view missing_message = "fixture has no such input") {
  const auto found = std::ranges::find_if(inputs, [&](const auto &input) {
    return input.reference().name() == replacement.reference().name();
  });
  engine::test_support::expect(found != inputs.end(), missing_message);
  *found = std::move(replacement);
}

inline void replace_or_append_input(
    std::vector<::kamerton::artifacts::ArtifactPayload> &inputs,
    ::kamerton::artifacts::ArtifactPayload replacement) {
  const auto found = std::ranges::find_if(inputs, [&](const auto &input) {
    return input.reference().name() == replacement.reference().name();
  });
  if (found == inputs.end()) {
    inputs.push_back(std::move(replacement));
  } else {
    *found = std::move(replacement);
  }
}

inline void corrupt_tensor_last_byte(
    std::vector<::kamerton::artifacts::ArtifactPayload> &inputs,
    const std::string &name,
    std::string_view missing_message = "fixture has no such input") {
  auto bytes = copy_bytes(named_input(inputs, name).bytes());
  bytes.back() ^= std::byte{1U};
  replace_input(inputs, tensor_input(name, std::move(bytes)), missing_message);
}

inline void optional_authority_input(
    std::vector<::kamerton::artifacts::ArtifactPayload> &inputs,
    const std::string &name) {
  inputs.push_back(json_input(
      name, ::kamerton::contracts::protocol::engine_protocol_contract_id,
      ::kamerton::test::bytes_of("{}")));
}

inline void
erase_input(std::vector<::kamerton::artifacts::ArtifactPayload> &inputs,
            std::string_view name) {
  std::erase_if(inputs, [name](const auto &input) {
    return input.reference().name() == name;
  });
}

inline void apply_continued_state(
    std::vector<::kamerton::artifacts::ArtifactPayload> &inputs,
    const std::filesystem::path &producer_directory,
    std::string_view state_contract = "kamerton:optimizer_state:1.0",
    std::string_view missing_message = "fixture has no such input") {
  replace_input(inputs,
                tensor_input("parameters",
                             published(producer_directory, "next_parameters")),
                missing_message);
  replace_input(inputs,
                tensor_input("optimizer_state_tensorpack",
                             published(producer_directory,
                                       "next_optimizer_state_tensorpack")),
                missing_message);
  replace_input(
      inputs,
      json_input("optimizer_state", state_contract,
                 published(producer_directory, "next_optimizer_state")),
      missing_message);
  replace_input(
      inputs,
      json_input("neuron_reset_ledger", state_contract,
                 published(producer_directory, "next_neuron_reset_ledger")),
      missing_message);
}

inline void
retain_request(const std::filesystem::path &directory, std::string_view request,
               std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  write_fixture(directory / "request.json",
                ::kamerton::test::bytes_of(request));
  for (const auto &input : inputs) {
    write_fixture(directory / input.reference().path(), input.bytes());
  }
}

[[nodiscard]] inline std::filesystem::path run_process_case(
    std::string_view prefix, std::string_view executable,
    std::string_view request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    int expected_exit = 0,
    std::string_view failure_message = "ordinary process exit class differs") {
  const auto directory = case_directory(prefix);
  retain_request(directory, request, inputs);
  engine::test_support::expect(
      run_executable(directory, executable) == expected_exit, failure_message);
  return directory;
}

[[nodiscard]] inline ExecutionResult run_execution_process(
    std::string_view prefix, std::string_view request_text,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::string_view failure_message = "ordinary continuation process failed") {
  const auto directory = run_process_case(prefix, request.verb(), request_text,
                                          inputs, 0, failure_message);
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  for (const auto &output : request.expected_outputs()) {
    outputs.emplace_back(
        output, ::kamerton::artifacts::read_bounded_file(
                    directory / output.path(), maximum_artifact_bytes));
  }
  return {0U, published(directory, "report.json"), std::move(outputs)};
}

} // namespace kamerton::hip::runner::process_test_support
