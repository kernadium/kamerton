#include "doctest/doctest.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>

#include "../../../test/process_test_support.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "runner_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace support = runner::test_support;

// Derived: SHA-256 of the literal ASCII fixture "original", independently
// calculated by sha256sum. This is a receipt-authentication control, not a KAT.
constexpr std::string_view original_receipt_sha256 =
    "0682c5f2076f099c34cfdd15a9e063849ed437a49677e6fcc5b4198c76575be5";

[[nodiscard]] ::kamerton::artifacts::NativeProducerIdentity
producer_input(const std::filesystem::path &receipt_path) {
  static constexpr std::array roots{std::string_view{"src/cpp/artifacts"},
                                    std::string_view{"src/cpp/contracts"}};
  return {
      .family_id = "cpp_hip",
      .engine_id = "cpp_hip",
      .registered = false,
      .compiler_name = "synthetic-compiler",
      .compiler_version = "synthetic-version",
      .clang_target_triple = "synthetic-target",
      .source_tree = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      .source_roots = roots,
      .dependency_lock_absence_reason =
          "synthetic test without package dependencies",
      .receipt_path = receipt_path,
      .receipt_sha256 = original_receipt_sha256,
      .maximum_artifact_bytes = 512ULL * 1024ULL * 1024ULL,
  };
}

[[nodiscard]] std::filesystem::path case_directory() {
  return ::kamerton::test::process::case_directory("publication");
}

void expect_output_commit_failed(
    const std::filesystem::path &root,
    std::span<const ::kamerton::artifacts::ArtifactWrite> writes,
    const char *failure_message) {
  ::kamerton::artifacts::FilesystemArtifactWriter writer;
  try {
    static_cast<void>(writer.publish_create_once(root, writes));
    FAIL(failure_message);
  } catch (const ::kamerton::artifacts::ArtifactError &error) {
    CHECK(error.code() ==
          ::kamerton::artifacts::ArtifactErrorCode::output_commit_failed);
  }
}

TEST_CASE("Should roll back only owned outputs when a later create-once commit "
          "collides") {
  // Given: a valid first destination and an existing final report owned by
  // someone else.
  const auto directory = case_directory();
  const auto report_path = directory / "report.json";
  {
    std::ofstream occupied(report_path, std::ios::binary | std::ios::noreplace);
    occupied << "occupied";
    if (!occupied) {
      throw std::runtime_error("cannot prepare occupied report fixture");
    }
  }
  const std::array writes{
      ::kamerton::artifacts::ArtifactWrite(directory / "parameters",
                                           support::bytes("private"), false),
      ::kamerton::artifacts::ArtifactWrite(
          report_path, support::bytes("candidate-report"), true)};
  // When: the actual writer commits the first artifact then cannot create the
  // report.
  expect_output_commit_failed(directory, writes,
                              "occupied report was overwritten");
  // Then: rollback removes its own artifact/staging links but never the
  // occupied report.
  CHECK(!std::filesystem::exists(directory / "parameters"));
  CHECK(::kamerton::artifacts::read_bounded_file(report_path, 8U) ==
        support::bytes("occupied"));
  CHECK(std::distance(std::filesystem::directory_iterator(directory),
                      std::filesystem::directory_iterator{}) == 1);
}

TEST_CASE("Should refuse symlink ancestry when an output would leave its "
          "declared directory") {
  // Given: a declared output whose parent redirects outside the output root.
  const auto directory = case_directory();
  const auto inside = directory / "inside";
  const auto outside = directory / "outside";
  std::filesystem::create_directory(inside);
  std::filesystem::create_directory(outside);
  std::filesystem::create_directory_symlink(outside, inside / "redirect");
  const std::array writes{::kamerton::artifacts::ArtifactWrite(
      inside / "redirect" / "report.json", support::bytes("report"), true)};
  // When: anchored directory admission reaches the symlink.
  expect_output_commit_failed(inside, writes, "symlink ancestry was followed");
  // Then: nothing is published through the redirect, and the caller's link
  // survives.
  CHECK(std::filesystem::is_empty(outside));
  CHECK(std::filesystem::is_symlink(inside / "redirect"));
}

TEST_CASE("Should preserve every byte when bulk publication crosses "
          "stream-buffer boundaries") {
  // Given: binary payload bytes spanning two complete 4096-byte chunks and a
  // tail.
  const auto directory = case_directory();
  std::vector<std::byte> bytes(8193U);
  for (std::size_t index = 0U; index < bytes.size(); ++index) {
    bytes[index] = static_cast<std::byte>(index % 256U);
  }
  const std::array writes{
      ::kamerton::artifacts::ArtifactWrite(directory / "payload", bytes, false),
      ::kamerton::artifacts::ArtifactWrite(directory / "report",
                                           support::bytes("report"), true)};
  ::kamerton::artifacts::FilesystemArtifactWriter writer;
  // When: the anchored writer uses its existing FILE handle through bulk stdio.
  const auto receipts = writer.publish_create_once(directory, writes);
  // Then: complete byte authentication and the final partial chunk are
  // preserved.
  CHECK(receipts.size() == 2U);
  CHECK(::kamerton::artifacts::read_bounded_file(directory / "payload",
                                                 bytes.size()) == bytes);
}

TEST_CASE("Should project the compiled receipt identity when actual build "
          "artifact bytes match") {
  // Given: independently identified fixture bytes, published at a fresh path.
  const auto path = case_directory() / "compiler-inputs.json";
  {
    std::ofstream output(path, std::ios::binary | std::ios::noreplace);
    output << "original";
    REQUIRE(output.good());
  }
  // When: producer composition authenticates its compiled receipt identity.
  const auto projected = ::kamerton::artifacts::verified_build_artifact_json(
      path, original_receipt_sha256, 8U);
  // Then: the existing path/digest artifact shape names those actual bytes.
  namespace wire = kamerton::contracts::protocol::detail;
  const auto &object = wire::require_object(projected, "build artifact");
  CHECK(wire::require_string(wire::required(object, "path", "artifact"),
                             "path") == path.string());
  CHECK(wire::require_string(wire::required(object, "sha256", "artifact"),
                             "digest") == original_receipt_sha256);
}

TEST_CASE("Should refuse altered dependency evidence when the native receipt "
          "differs from its compiled identity") {
  // Given: replacement evidence cannot change the identity embedded in a
  // binary.
  const auto path = case_directory() / "compiler-inputs.json";
  {
    std::ofstream output(path, std::ios::binary | std::ios::noreplace);
    output << "tampered";
    REQUIRE(output.good());
  }
  // When: the native producer rehashes the current receipt before reporting.
  // Then: even a self-consistent replacement evidence set cannot inherit the
  // build.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(::kamerton::artifacts::verified_build_artifact_json(
          path, original_receipt_sha256, 8U)),
      "native compiler input receipt differs from the compiled build",
      std::runtime_error);
}

TEST_CASE("Should preserve supplied producer fields when shared native "
          "assembly authenticates the receipt") {
  // Given: independent synthetic build fields, not actual build attestation.
  const auto path = case_directory() / "compiler-inputs.json";
  {
    std::ofstream output(path, std::ios::binary | std::ios::noreplace);
    output << "original";
    REQUIRE(output.good());
  }
  // When: the real shared assembler reads runtime identity and authenticates
  // the exact receipt bytes plus the running executable.
  namespace wire = ::kamerton::contracts::protocol::detail;
  const auto report = ::kamerton::artifacts::native_producer_identity_json(
      producer_input(path));
  const auto &producer = wire::require_object(report, "unit producer");
  const auto &implementation = wire::require_object(
      wire::required(producer, "implementation", "producer"), "implementation");
  // Then: caller-owned registration/engine metadata is preserved, not voted
  // into a registered engine by shared code.
  CHECK_FALSE(wire::require_boolean(
      wire::required(implementation, "registered", "implementation"),
      "registered"));
  CHECK(wire::require_string(
            wire::required(implementation, "family_id", "implementation"),
            "family") == "cpp_hip");
  CHECK(wire::require_string(
            wire::required(implementation, "engine_id", "implementation"),
            "engine") == "cpp_hip");
  const auto &toolchain = wire::require_array(
      wire::required(producer, "toolchain", "producer"), "toolchain");
  REQUIRE(toolchain.size() == 4U);
  const auto &compiler = wire::require_object(toolchain[0U], "compiler");
  CHECK(wire::require_string(wire::required(compiler, "version", "compiler"),
                             "version") == "synthetic-version");
  const auto &target = wire::require_object(toolchain[1U], "target");
  CHECK(wire::require_string(wire::required(target, "name", "target"),
                             "name") == "clang_target_triple");
  CHECK(wire::require_string(wire::required(target, "version", "target"),
                             "version") == "synthetic-target");
  const auto &source = wire::require_object(
      wire::required(producer, "source", "producer"), "source");
  CHECK(std::holds_alternative<std::nullptr_t>(
      wire::required(source, "commit", "source").storage));
  const auto &roots =
      wire::require_array(wire::required(source, "roots", "source"), "roots");
  REQUIRE(roots.size() == 2U);
  CHECK(wire::require_string(roots[0U], "first root") == "src/cpp/artifacts");
  CHECK(wire::require_string(roots[1U], "second root") == "src/cpp/contracts");
}

TEST_CASE("Should retain receipt authentication when shared native producer "
          "assembly receives altered evidence") {
  // Given: a changed receipt cannot replace the compiled selected identity.
  const auto path = case_directory() / "compiler-inputs.json";
  {
    std::ofstream output(path, std::ios::binary | std::ios::noreplace);
    output << "tampered";
    REQUIRE(output.good());
  }
  // When: the full shared producer assembler projects build artifacts.
  // Then: the original exact refusal propagates instead of publishing claims.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(::kamerton::artifacts::native_producer_identity_json(
          producer_input(path))),
      "native compiler input receipt differs from the compiled build",
      std::runtime_error);
}

} // namespace
