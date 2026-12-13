#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "probe_fixture.hpp"
#include "publication_test_support.hpp"
#include "roof_probe/atomic_file.hpp"
#include "roof_probe/command_line.hpp"
#include "roof_probe/errors.hpp"
#include "roof_probe/evidence_bundle.hpp"
#include "roof_probe/full_output.hpp"
#include "roof_probe/identity.hpp"
#include "roof_probe/report_writer.hpp"
#include "roof_probe/sha256.hpp"
#include "roof_probe/statistics.hpp"
#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {
namespace {

std::vector<PublicationStage> observed_publication_stages;

using testing::fixture_binding;
using testing::fixture_evidence;

namespace probe_testing = kamerton::hardware_limits::testing;
using probe_testing::read_text;
using probe_testing::TemporaryDirectory;
using probe_testing::write_text;

// SHA KATs run once through the shared CPU SHA adapter; ROCm aliases that
// same function. Its distinct executable/CAS bindings remain tested below.

TEST_CASE("Should count multiply and add work exactly when a rectangular GEMM "
          "is described") {
  // Given: fixed rectangular matrix dimensions.
  const MatrixDimensions dimensions{512, 384, 256};
  // When: a rectangular GEMM is described.
  const std::uint64_t operations = sgemm_operations_per_iteration(dimensions);
  // Then: count multiply and add work exactly.
  REQUIRE_MESSAGE(
      operations == 100'663'296,
      "SGEMM operations must count one multiply and add per contraction "
      "element");
}

TEST_CASE("Should derive the median rather than the best rate when eight raw "
          "durations are supplied") {
  // Given: eight increasing synchronized durations.
  const std::vector<std::uint64_t> durations = {
      10'000'000, 12'000'000, 14'000'000, 16'000'000,
      18'000'000, 20'000'000, 22'000'000, 24'000'000};
  // When: eight raw durations are supplied.
  const RawSampleSeries samples =
      derive_sample_series(2, 4, 1'000'000, durations);
  const double expected_first_rate = 400'000'000.0;
  // Derived independently: round each exact rational 4e15/duration to
  // binary64, then round the mean of the two middle binary64 values.
  // The resulting bits are 0x41ac258a0e38e38e, not a tolerance fit.
  const double expected_median = 0x1.c258a0e38e38ep+27;
  // Then: derive the median rather than the best rate.
  REQUIRE_MESSAGE(samples.rates_per_second.front() == expected_first_rate,
                  "raw duration rate derivation changed");
  REQUIRE_MESSAGE(
      samples.median_per_second == expected_median,
      "roof must be the sample median rather than the best observation");
  REQUIRE_MESSAGE(samples.median_per_second < samples.rates_per_second.front(),
                  "median roof must remain distinct from the best sample");
}

TEST_CASE("Should refuse an undersized sample series when only seven durations "
          "are supplied") {
  // Given: fewer than the mandatory eight raw samples.
  bool rejected_short_vector = false;
  // When: only seven durations are supplied.
  try {
    static_cast<void>(
        derive_sample_series(1, 1, 1, std::vector<std::uint64_t>(7, 1)));
  } catch (const ProbeError &) {
    rejected_short_vector = true;
  }
  // Then: refuse an undersized sample series.
  REQUIRE_MESSAGE(rejected_short_vector,
                  "fewer than eight roof samples must be rejected");
}

TEST_CASE("Should preserve the execution binding known answer when the "
          "complete runtime fixture is bound") {
  // Given: the independently pinned executable device and toolchain digest.
  // KAT: neutral Python owner, v1 domain and exact probe_fixture tuple
  // plus source "{}" with NUL-delimited field framing.
  constexpr std::string_view expected_digest =
      "4c0b47fe6125f6417d46ca02ccd16d3b8174f65a1305f603c963565f0c6e24c6";
  // When: the complete runtime fixture is bound.
  const ExecutionBinding binding = fixture_binding();
  // Then: preserve the execution binding known answer.
  REQUIRE_MESSAGE(
      binding.sha256 == expected_digest,
      "execution identity binding must remain interoperable with the neutral "
      "verifier");
}

TEST_CASE("Should preserve the measurement binding known answer when the "
          "format and probe settings are bound") {
  // Given: a fixed execution identity and probe settings.
  const ProbeSettings settings{8, 1, 1, 1, {100, 100, 100}, 2'000'000};
  // When: the format and probe settings are bound.
  const std::string digest = measurement_binding_digest({
      .session_id = "host-test",
      .execution_binding_sha256 =
          "3fff93eb8ac9d8afd7a67c6776b8676008e61c02483f75359c60b5f609f9e2f0",
      .settings = settings,
  });
  // Then: preserve the measurement binding known answer.
  // KAT: neutral Python owner, v1 domain and this fixed execution
  // digest/settings/FP32 tuple with NUL-delimited field framing.
  REQUIRE_MESSAGE(
      digest ==
          "20d1fc8ea9678c52e7660ce7a55ba766b11f93a3ebfdeebd49a9bb9381c2708b",
      "measurement settings binding must remain interoperable with the neutral "
      "verifier");
}

TEST_CASE("Should retain raw evidence and its schema when a complete report is "
          "rendered") {
  // Given: a complete compute and copy fixture.
  const RoofProbeEvidence evidence = fixture_evidence();
  // When: a complete report is rendered.
  const std::string report = render_report(evidence);
  // Then: retain raw evidence and its schema.
  REQUIRE_MESSAGE(report.find("\"evidence_kind\": \"executed_probe\"") !=
                      std::string::npos,
                  "report must identify physical execution evidence");
  REQUIRE_MESSAGE(
      report.find("\"schema_version\": \"2.0\"") != std::string::npos,
      "report must identify content-addressed executable evidence schema 2.0");
  REQUIRE_MESSAGE(report.find("\"sample_durations_nanoseconds\"") !=
                      std::string::npos,
                  "report must retain raw synchronized durations");
  REQUIRE_MESSAGE(report.find("\"median_per_second\": 2000000000") !=
                      std::string::npos,
                  "report must include the derived compute median");
}

TEST_CASE("Should preserve the first report when publication collides with an "
          "existing destination") {
  // Given: a fresh report fixture and output path.
  TemporaryDirectory directory;
  const std::filesystem::path report_path =
      directory.path() / "roof-report.json";
  const RoofProbeEvidence evidence = fixture_evidence();
  // When: publication collides with an existing destination.
  write_report_atomically(report_path, evidence);
  // Then: preserve the first report.
  const std::string retained_report = read_text(report_path);
  probe_testing::require_create_once_collision(
      report_path, retained_report,
      [&] { write_report_atomically(report_path, evidence); });
}

TEST_CASE("Should preserve unrelated temporary bytes when a report is "
          "published beside an unrelated temporary file") {
  // Given: an unrelated temporary file next to the report destination.
  const probe_testing::UnrelatedTemporaryFixture fixture(
      "roof-report.json", "retained concurrent writer sentinel");
  // When: a report is published beside that unrelated temporary file.
  write_report_atomically(fixture.report(), fixture_evidence());
  // Then: preserve unrelated temporary bytes.
  fixture.require_preserved();
}

TEST_CASE("Should publish exact fallback bytes when the proc descriptor link "
          "path is used") {
  // Given: a fresh destination and known payload.
  TemporaryDirectory directory;
  const std::filesystem::path report_path =
      directory.path() / "roof-report.json";
  constexpr std::string_view contents = "proc-descriptor-fallback";
  // When: the proc descriptor link path is used.
  testing::publish_new_file_with_proc_descriptor_link(report_path, contents);
  // Then: publish exact fallback bytes.
  REQUIRE_MESSAGE(
      read_text(report_path) == contents,
      "unprivileged /proc/self/fd fallback must publish exact bytes");
}

TEST_CASE("Should preserve the destination link and its target when "
          "publication encounters a symlink destination") {
  // Given: a destination symlink and incumbent target bytes.
  TemporaryDirectory directory;
  const std::filesystem::path target = directory.path() / "target.json";
  const std::filesystem::path report_path =
      directory.path() / "roof-report.json";
  write_text(target, "incumbent-target");
  std::filesystem::create_symlink(target.filename(), report_path);
  bool collision_rejected = false;
  // When: publication encounters a symlink destination.
  try {
    publish_new_file_atomically(report_path, "challenger");
  } catch (const ProbeError &) {
    collision_rejected = true;
  }
  // Then: preserve the destination link and its target.
  REQUIRE_MESSAGE(
      collision_rejected,
      "symlink destination must be an explicit create-once collision");
  REQUIRE_MESSAGE(std::filesystem::is_symlink(report_path),
                  "destination symlink identity must survive");
  REQUIRE_MESSAGE(read_text(target) == "incumbent-target",
                  "symlink target bytes must survive");
}

TEST_CASE("Should refuse external publication when the parent directory is a "
          "symlink") {
  // Given: an external directory reached through a declared parent link.
  TemporaryDirectory directory;
  const std::filesystem::path external_directory =
      directory.path() / "external";
  const std::filesystem::path linked_parent =
      directory.path() / "linked-parent";
  std::filesystem::create_directory(external_directory);
  std::filesystem::create_directory_symlink(external_directory.filename(),
                                            linked_parent);
  const std::filesystem::path external_report =
      external_directory / "roof-report.json";
  bool symlink_rejected = false;
  // When: the parent directory is a symlink.
  try {
    publish_new_file_atomically(linked_parent / "roof-report.json",
                                "challenger");
  } catch (const ProbeError &) {
    symlink_rejected = true;
  }
  // Then: refuse external publication.
  REQUIRE_MESSAGE(symlink_rejected,
                  "symlinked roof-report parent must fail closed");
  REQUIRE_MESSAGE(
      !std::filesystem::exists(external_report),
      "symlink rejection must not create an artifact outside the declared "
      "parent");
  REQUIRE_MESSAGE(std::filesystem::is_symlink(linked_parent),
                  "symlinked parent identity must remain untouched");
}

void replace_link_with_foreign_bytes(const PublicationStage stage,
                                     const std::filesystem::path &destination) {
  if (stage != PublicationStage::linked_before_directory_sync) {
    return;
  }
  std::filesystem::remove(destination);
  write_text(destination, "foreign-replacement");
}

TEST_CASE("Should retain a foreign replacement inode when another writer "
          "replaces a linked report") {
  // Given: a fresh path and a post-link replacement observer.
  TemporaryDirectory directory;
  const std::filesystem::path report_path =
      directory.path() / "roof-report.json";
  bool replacement_rejected = false;
  // When: another writer replaces a linked report.
  try {
    publish_new_file_atomically(report_path, "candidate",
                                replace_link_with_foreign_bytes);
  } catch (const ProbeError &) {
    replacement_rejected = true;
  }
  // Then: retain a foreign replacement inode.
  REQUIRE_MESSAGE(
      replacement_rejected,
      "post-link foreign replacement must fail inode authentication");
  REQUIRE_MESSAGE(
      read_text(report_path) == "foreign-replacement",
      "identity-owned rollback must preserve the foreign replacement inode");
}

void interrupt_after_link(const PublicationStage stage,
                          const std::filesystem::path &destination) {
  if (stage == PublicationStage::linked_before_directory_sync) {
    throw ProbeError("injected post-link cancellation: " +
                     destination.string());
  }
}

TEST_CASE("Should roll back only the owned report when publication is "
          "interrupted after linking") {
  // Given: a fresh path and an observer that throws after link.
  TemporaryDirectory directory;
  const std::filesystem::path report_path =
      directory.path() / "roof-report.json";
  bool interruption_observed = false;
  // When: publication is interrupted after linking.
  try {
    publish_new_file_atomically(report_path, "candidate", interrupt_after_link);
  } catch (const ProbeError &) {
    interruption_observed = true;
  }
  // Then: roll back only the owned report.
  REQUIRE_MESSAGE(interruption_observed,
                  "post-link interruption control must execute");
  REQUIRE_MESSAGE(
      !std::filesystem::exists(report_path),
      "post-link failure must remove only its receipt-owned destination");
}

void collect_publication_stage(const PublicationStage stage,
                               const std::filesystem::path &destination) {
  REQUIRE_MESSAGE(!destination.empty(),
                  "publication observer destination must remain explicit");
  observed_publication_stages.push_back(stage);
}

TEST_CASE("Should synchronize file before link and directory after link when "
          "publication completes") {
  // Given: an observer recording every publication stage.
  TemporaryDirectory directory;
  observed_publication_stages.clear();
  // When: publication completes.
  publish_new_file_atomically(directory.path() / "roof-report.json",
                              "candidate", collect_publication_stage);
  // Then: synchronize file before link and directory after link.
  const std::vector expected{PublicationStage::file_synchronized,
                             PublicationStage::before_link,
                             PublicationStage::linked_before_directory_sync,
                             PublicationStage::directory_synchronized};
  REQUIRE_MESSAGE(
      observed_publication_stages == expected,
      "file fsync, link, and parent-directory fsync stages must retain "
      "exact order");
}

TEST_CASE("Should retain original executable bytes when the mutable producer "
          "is rebuilt") {
  // Given: an original executable and a fresh evidence store.
  TemporaryDirectory directory;
  const auto [repository, executable, evidence_root] =
      testing::executable_store_fixture(directory.path(),
                                        "first executable bytes");
  const ExecutableIdentity retained = retain_executable_evidence({
      .repository_root = repository,
      .evidence_root = evidence_root,
      .executable_source = executable,
  });
  const std::filesystem::path evidence =
      repository / retained.evidence_repository_relative_path;
  REQUIRE_MESSAGE(evidence.filename() == retained.sha256,
                  "retained executable filename must equal its SHA-256");
  REQUIRE_MESSAGE(
      read_text(evidence) == "first executable bytes",
      "content-addressed executable must preserve the exact executed bytes");
  require_executable_evidence_unchanged(repository, retained, executable);
  // When: the already admitted mutable producer is rebuilt.
  write_text(executable, "later rebuilt executable bytes");
  // Then: the original retained bytes remain independent of that producer.
  REQUIRE_MESSAGE(
      read_text(evidence) == "first executable bytes",
      "later origin rebuild must not change retained executable evidence");
}

TEST_CASE("Should refuse corrupted retained executable bytes when the evidence "
          "object is changed") {
  // Given: an authenticated executable copied into the evidence store.
  TemporaryDirectory directory;
  const auto [repository, executable, evidence_root] =
      testing::executable_store_fixture(directory.path(),
                                        "authenticated executable bytes");
  const ExecutableIdentity retained = retain_executable_evidence({
      .repository_root = repository,
      .evidence_root = evidence_root,
      .executable_source = executable,
  });
  // When: the evidence object is changed.
  write_text(repository / retained.evidence_repository_relative_path,
             "foreign retained bytes");
  // Then: refuse corrupted retained executable bytes.
  probe_testing::require_throws_error<ProbeError>(
      [&] {
        require_executable_evidence_unchanged(repository, retained, executable);
      },
      "retained executable corruption must fail before report publication");
}

TEST_CASE("Should refuse external evidence publication when the evidence root "
          "is a symlink") {
  // Given: a producer beneath a repository with a linked evidence root.
  TemporaryDirectory directory;
  const std::filesystem::path repository = directory.path() / "repository";
  const std::filesystem::path executable =
      repository / "build" / "rocm-roof-probe";
  const std::filesystem::path external = repository / "external";
  const std::filesystem::path evidence_root = repository / "evidence";
  std::filesystem::create_directories(executable.parent_path());
  std::filesystem::create_directory(external);
  std::filesystem::create_directory_symlink(external.filename(), evidence_root);
  write_text(executable, "authenticated executable bytes");
  // When: evidence retention resolves the symlinked evidence root.
  const std::string refusal =
      probe_testing::capture_error_message<ProbeError>([&] {
        static_cast<void>(retain_executable_evidence({
            .repository_root = repository,
            .evidence_root = evidence_root,
            .executable_source = executable,
        }));
      });
  // Then: refuse external evidence publication.
  REQUIRE_MESSAGE(
      refusal.starts_with(
          "ROCm-roof evidence root must be a pre-existing directory: "),
      "symlinked evidence root must fail closed");
  REQUIRE_MESSAGE(
      std::filesystem::is_empty(external),
      "symlinked evidence root rejection must not publish outside the "
      "repository path");
}

TEST_CASE("Should refuse evidence root traversal through a symbolic link when "
          "path contains parent traversal") {
  // Given: a repository evidence directory and symlinks pointing outside it.
  TemporaryDirectory directory;
  const auto fixture =
      probe_testing::prepare_symlink_traversal_fixture(directory.path());
  const std::filesystem::path executable =
      fixture.repository / "build" / "rocm-roof-probe";
  std::filesystem::create_directories(executable.parent_path());
  write_text(executable, "authenticated executable bytes");
  // When: evidence retention resolves both link/.. evidence roots.
  const std::string existing_refusal =
      probe_testing::capture_error_message<ProbeError>([&] {
        static_cast<void>(retain_executable_evidence({
            .repository_root = fixture.repository,
            .evidence_root = fixture.existing_traversal,
            .executable_source = executable,
        }));
      });
  const std::string missing_refusal =
      probe_testing::capture_error_message<ProbeError>([&] {
        static_cast<void>(retain_executable_evidence({
            .repository_root = fixture.repository,
            .evidence_root = fixture.missing_traversal,
            .executable_source = executable,
        }));
      });
  // Then: both paths refuse with the exact symlink-traversal message and leave
  // external directories untouched.
  CHECK(existing_refusal ==
        "ROCm-roof evidence root must not traverse symbolic links");
  CHECK(missing_refusal ==
        "ROCm-roof evidence root must not traverse symbolic links");
  CHECK(std::filesystem::is_empty(fixture.outside_evidence));
}

TEST_CASE("Should preserve ROCm command-line refusal wording and "
          "repeat-before-unknown precedence when options are invalid") {
  // Given: invalid ROCm roof argument lists covering repeat precedence,
  // unknown options, missing double-dash prefixes, and missing values.
  const auto parse = [](std::initializer_list<const char *> args) {
    return probe_testing::capture_command_line_error<CommandLineError>(
        parse_command_line, args);
  };
  // When: the ROCm command-line parser validates each invalid invocation.
  const std::string repeat_refusal = parse(
      {"rocm-roof-probe", "--zeta", "1", "--samples", "8", "--samples", "9"});
  const std::string unknown_refusal = parse({"rocm-roof-probe", "--zeta", "1"});
  const std::string prefix_refusal = parse({"rocm-roof-probe", "samples", "8"});
  const std::string value_refusal = parse({"rocm-roof-probe", "--samples"});
  // Then: exact literal refusal messages and repeat precedence hold.
  CHECK(repeat_refusal == "roof-probe option is repeated: --samples");
  CHECK(unknown_refusal == "unknown roof-probe option: --zeta");
  CHECK(prefix_refusal ==
        "every roof-probe option must be a --name VALUE pair");
  CHECK(value_refusal == "every roof-probe option must be a --name VALUE pair");
}

} // namespace
} // namespace kamerton::roof_probe
