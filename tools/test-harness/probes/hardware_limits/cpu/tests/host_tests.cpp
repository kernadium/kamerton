#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cpu_roof_probe/atomic_file.hpp"
#include "cpu_roof_probe/command_line.hpp"
#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/evidence_bundle.hpp"
#include "cpu_roof_probe/fitness.hpp"
#include "cpu_roof_probe/identity.hpp"
#include "cpu_roof_probe/linux_text.hpp"
#include "cpu_roof_probe/measurements.hpp"
#include "cpu_roof_probe/report.hpp"
#include "cpu_roof_probe/sha256.hpp"
#include "cpu_roof_probe/types.hpp"
#include "publication_test_support.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

namespace probe_testing = kamerton::hardware_limits::testing;
using probe_testing::read_text;
using probe_testing::TemporaryDirectory;
using probe_testing::write_text;

TEST_CASE("Should preserve SHA256 known answers when empty and abc bytes are "
          "hashed") {
  // Given: the frozen empty and abc inputs.
  constexpr std::string_view empty_input = "";
  constexpr std::string_view abc_input = "abc";
  // When: empty and abc bytes are hashed.
  const auto empty_digest = sha256_text(empty_input);
  const auto abc_digest = sha256_text(abc_input);
  // Then: preserve SHA256 known answers.
  REQUIRE_MESSAGE(
      empty_digest ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "empty SHA-256 known answer changed");
  REQUIRE_MESSAGE(
      abc_digest ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      "abc SHA-256 known answer changed");
}

TEST_CASE("Should canonicalize CPU lists and reject descending ranges when CPU "
          "ranges are parsed") {
  // Given: a mixed CPU range list and a descending range.
  const std::string valid_list = "0,2-4,7";
  const std::string descending_list = "4-2";
  // When: CPU ranges are parsed.
  const auto canonical = format_cpu_list(parse_cpu_list(valid_list));
  bool rejected = false;
  try {
    static_cast<void>(parse_cpu_list(descending_list));
  } catch (const ProbeError &) {
    rejected = true;
  }
  // Then: valid ranges canonicalize and descending ranges refuse.
  REQUIRE_MESSAGE(canonical == "0,2-4,7", "CPU-list canonicalization changed");
  REQUIRE_MESSAGE(rejected, "descending CPU range must be rejected");
}

TEST_CASE("Should recompute work and the sample median when exact dimensions "
          "and raw durations are supplied") {
  // Given: a rectangular GEMM and eight increasing durations.
  const MatrixDimensions dimensions{512, 384, 256};
  REQUIRE_MESSAGE(sgemm_operations_per_iteration(dimensions) == 100'663'296,
                  "SGEMM operation convention changed");
  const std::vector<std::uint64_t> durations = {
      10'000'000, 12'000'000, 14'000'000, 16'000'000,
      18'000'000, 20'000'000, 22'000'000, 24'000'000};
  // When: exact dimensions and raw durations are supplied.
  const RawSampleSeries samples =
      derive_sample_series(3, 4, 1'000'000, durations);
  // Then: recompute work and the sample median.
  REQUIRE_MESSAGE(samples.rates_per_second.front() == 400'000'000.0,
                  "raw-duration rate derivation changed");
  REQUIRE_MESSAGE(samples.median_per_second < samples.rates_per_second.front(),
                  "median roof must remain distinct from best sample");
}

[[nodiscard]] FitnessEvidence fixture_fitness() {
  const FitnessScope scope{
      "/proc/stat",
      "linux_proc_stat_aggregate_cpu_first_eight_counters_whole_host",
      "/proc/loadavg",
      "linux_proc_loadavg_as_exposed_in_current_container_host_relationship_"
      "unverified",
      "/proc/meminfo",
      "/proc/vmstat",
      "linux_proc_vmstat_pswpin_pswpout_whole_host",
      "/sys/devices/fixture/temp1_input",
      "current_linux_pid_namespace_only",
      "pid:[1234]",
      "diagnostic_only_host_competitor_absence_unassessable"};
  const std::vector<FitnessSample> preflight = {
      {0,
       0,
       0.25,
       50'000,
       100'000,
       90'000,
       4096,
       4096,
       {1000, 0, 500, 20000, 1000, 0, 0, 0},
       12,
       1276},
      {1,
       10'000'000'000,
       0.30,
       50'100,
       100'000,
       90'000,
       4096,
       4096,
       {1010, 0, 505, 20985, 1000, 0, 0, 0},
       12,
       1276},
      {2,
       20'000'000'000,
       0.35,
       50'200,
       100'000,
       90'000,
       4096,
       4096,
       {1020, 0, 510, 21970, 1000, 0, 0, 0},
       12,
       1276},
      {3,
       30'000'000'000,
       0.40,
       50'300,
       100'000,
       90'000,
       4096,
       4096,
       {1030, 0, 515, 22955, 1000, 0, 0, 0},
       12,
       1276}};
  return FitnessEvidence{scope,
                         1'000'000'000,
                         preflight,
                         {4,
                          40'000'000'000,
                          1.0,
                          51'000,
                          100'000,
                          89'000,
                          4096,
                          4096,
                          {1500, 0, 600, 23500, 1000, 0, 0, 0},
                          12,
                          1276},
                         700,
                         true};
}

[[nodiscard]] RoofProbeEvidence fixture_evidence() {
  const std::string library_sha256 = "1" + std::string(63, '0');
  const std::string executable_sha256 = "2" + std::string(63, '0');
  const FileIdentity library{"/usr/lib64/libfixture.so",
                             "evidence/sha256/" + library_sha256,
                             library_sha256, 10};
  const ExecutableIdentity executable{
      "/repo/cpu-roof-probe", "benchmarks/cpu-roof-probe/probe",
      "evidence/sha256/" + executable_sha256, executable_sha256, 20};
  const CpuIdentity cpu{"AuthenticAMD",
                        "Fixture CPU",
                        "x86_64",
                        "0-1",
                        "0-1",
                        "0-1",
                        {{0, 0, 0, 0}, {1, 0, 0, 0}},
                        2,
                        2,
                        1,
                        1,
                        "0",
                        1,
                        1'048'576,
                        "avx2 fma",
                        sha256_text("avx2 fma")};
  const ExecutionBinding binding{
      executable,
      {"Linux", "6.0-fixture", "x86_64", "2.40", "little"},
      cpu,
      {"1.1.0", "Release", "GNU", "16", 202002, 201511},
      {"OpenBLAS", "OpenBLAS fixture USE_OPENMP", "ZEN", "openmp", 2, "true",
       library, library},
      "3" + std::string(63, '0'),
      "{}"};
  const MachineState state{
      "0-1",
      0.25,
      {{0, "performance", "performance", 1'000'000, 5'000'000, 4'000'000},
       {1, "performance", "performance", 1'000'000, 5'000'000, 4'000'000}}};
  const ProbeSettings settings{"host-test",
                               "/repo",
                               "/repo/cpu-roof-probe",
                               "/repo/report",
                               "/repo/evidence/sha256",
                               "/usr/lib64/libfixture.so",
                               "/sys/devices/fixture/temp1_input",
                               {0, 1},
                               2,
                               3,
                               8,
                               1,
                               2,
                               {8, 8, 8},
                               4'194'304};
  const std::vector<std::uint64_t> durations(8, 1'000'000);
  RawSampleSeries compute = derive_sample_series(3, 1, 1024, durations);
  RawSampleSeries bandwidth = derive_sample_series(3, 2, 8'388'608, durations);
  const std::vector<float> observed_values(8, 8.0F);
  const std::vector<std::string> hashes(8, "4" + std::string(63, '0'));
  const std::vector<std::vector<std::uint8_t>> boundaries(8, {17, 17, 142});
  RoofProbeEvidence evidence{
      "host-test",
      binding,
      "",
      state,
      state,
      fixture_fitness(),
      settings,
      {std::move(compute),
       {"0x7fc00001", 0, 8.0F, observed_values, hashes.front(), hashes}},
      {std::move(bandwidth),
       {{0, 2'097'152, 4'194'303},
        {238, 238, 113},
        {17, 17, 142},
        boundaries,
        hashes.front(),
        hashes}}};
  evidence.measurement_binding_sha256 = measurement_binding_digest(evidence);
  return evidence;
}

TEST_CASE("Should retain original raw evidence when an existing report is "
          "published again") {
  // Given: a complete report fixture and a fresh output path.
  TemporaryDirectory directory;
  const std::filesystem::path report = directory.path() / "cpu-roof.json";
  const RoofProbeEvidence evidence = fixture_evidence();
  // When: an existing report is published again.
  write_report_atomically(report, evidence);
  // Then: retain original raw evidence.
  const std::string retained = read_text(report);
  REQUIRE_MESSAGE(retained.find("\"sample_durations_nanoseconds\"") !=
                      std::string::npos,
                  "CPU-roof report omitted raw durations");
  REQUIRE_MESSAGE(
      (retained.find("\"preflight_interval_nanoseconds\":\"10000000000\"") !=
           std::string::npos &&
       retained.find(
           "\"publication_scope\":"
           "\"diagnostic_only_host_competitor_absence_unassessable\"") !=
           std::string::npos),
      "CPU-roof report omitted sustained fitness samples or scope");
  probe_testing::require_create_once_collision(
      report, retained, [&] { write_report_atomically(report, evidence); });
}

void create_competing_destination(const std::filesystem::path &destination) {
  const std::string foreign_bytes = "replacement-race-foreign-bytes";
  std::ofstream replacement(destination, std::ios::binary);
  replacement << foreign_bytes;
  replacement.close();
}

TEST_CASE("Should preserve unrelated temporary bytes when a report is "
          "published beside an unrelated temporary path") {
  // Given: an unrelated writer's temporary file next to the report destination.
  const probe_testing::UnrelatedTemporaryFixture fixture(
      "cpu-roof.json", "concurrent-writer-identity");
  // When: a report is published beside that unrelated temporary path.
  write_report_atomically(fixture.report(), fixture_evidence());
  // Then: preserve unrelated temporary bytes.
  fixture.require_preserved();
}

TEST_CASE("Should preserve a competing destination when another writer "
          "publishes before the link") {
  // Given: a fresh report path and a competing destination observer.
  TemporaryDirectory directory;
  const std::filesystem::path report = directory.path() / "cpu-roof.json";
  bool replacement_rejected = false;
  // When: another writer publishes before the link.
  try {
    testing::publish_new_file_atomically_with_observer(
        report, "trusted-report-bytes", create_competing_destination);
  } catch (const ProbeError &) {
    replacement_rejected = true;
  }
  // Then: preserve a competing destination.
  REQUIRE_MESSAGE(replacement_rejected,
                  "competing destination must reject trusted link publication");
  REQUIRE_MESSAGE(
      read_text(report) == "replacement-race-foreign-bytes",
      "create-once publication clobbered the competing destination inode");
}

TEST_CASE("Should reject an incomplete Linux text read when the stream cannot "
          "supply file bytes") {
  // Given: an ordinary text file and a directory that cannot supply file bytes.
  TemporaryDirectory directory;
  const auto source = directory.path() / "linux-text";
  write_text(source, "first\nsecond\n");
  // When: the production reader consumes the file and unreadable directory.
  const std::string observed = read_linux_text(source);
  const std::string directory_error =
      probe_testing::capture_error_message<ProbeError>(
          [&] { static_cast<void>(read_linux_text(directory.path())); });
  // Then: full text preserves internal newlines; an actual read error refuses.
  CHECK(observed == "first\nsecond");
  CHECK(!directory_error.empty());
}

TEST_CASE("Should authenticate retained content independently of mutable "
          "origins when producer or retained bytes change") {
  // Given: an original producer and a content-addressed evidence root.
  TemporaryDirectory directory;
  const std::filesystem::path source = directory.path() / "mutable-producer";
  const std::filesystem::path evidence_root =
      directory.path() / "evidence" / "sha256";
  std::filesystem::create_directories(evidence_root);
  {
    std::ofstream output(source, std::ios::binary);
    output << "original-producer-bytes";
  }
  const ProbeSettings settings{"evidence-host-test",
                               directory.path(),
                               source,
                               directory.path() / "report.json",
                               evidence_root,
                               source,
                               source,
                               {0},
                               1,
                               1,
                               8,
                               1,
                               1,
                               {8, 8, 8},
                               4096};
  const FileIdentity original = file_identity(source);
  // When: producer or retained bytes change.
  const FileIdentity retained =
      retain_file_in_evidence_store(settings, original);
  const std::filesystem::path retained_path =
      directory.path() / retained.evidence_repository_relative_path;
  // Then: authenticate retained content independently of mutable origins.
  REQUIRE_MESSAGE(
      read_text(retained_path) == "original-producer-bytes",
      "content-addressed evidence did not retain exact source bytes");
  const ExecutableIdentity executable{
      original.origin_absolute_path, "mutable-producer",
      retained.evidence_repository_relative_path, original.sha256,
      original.byte_count};
  const ExecutionBinding binding{executable,
                                 {},
                                 {},
                                 {},
                                 {"OpenBLAS", "fixture", "fixture", "openmp", 1,
                                  "true", retained, retained},
                                 "",
                                 "{}"};
  require_unchanged_origin_receipts(binding);
  {
    std::ofstream output(source, std::ios::binary | std::ios::trunc);
    output << "rebuilt-producer-bytes";
  }
  const FileIdentity reloaded =
      retain_file_in_evidence_store(settings, original);
  REQUIRE_MESSAGE(
      (reloaded.sha256 == retained.sha256 &&
       read_text(retained_path) == "original-producer-bytes"),
      "origin rebuild invalidated retained content-addressed evidence");
  probe_testing::require_throws_error<ProbeError>(
      [&] { require_unchanged_origin_receipts(binding); },
      "origin rebuild before report commit must "
      "invalidate its in-memory receipt");
  write_text(retained_path, "corrupt-retained-bytes");
  probe_testing::require_throws_error<ProbeError>(
      [&] {
        static_cast<void>(retain_file_in_evidence_store(settings, original));
      },
      "corrupt content-addressed evidence must be rejected");
}

TEST_CASE("Should refuse evidence creation outside its parent when a symbolic "
          "link is present in the evidence ancestry") {
  // Given: a declared repository with a symlink to an external directory.
  TemporaryDirectory directory;
  const std::filesystem::path repository = directory.path() / "repository";
  const std::filesystem::path outside = directory.path() / "outside";
  std::filesystem::create_directories(repository);
  std::filesystem::create_directories(outside);
  std::filesystem::create_directory_symlink(outside,
                                            repository / "linked-evidence");
  const ProbeSettings settings{"symlink-host-test",
                               repository,
                               repository / "probe",
                               repository / "report.json",
                               repository / "linked-evidence" / "new" /
                                   "sha256",
                               repository / "blas",
                               repository / "temperature",
                               {0},
                               1,
                               1,
                               8,
                               1,
                               1,
                               {8, 8, 8},
                               4096};
  // When: evidence preflight resolves the symlinked ancestry.
  const std::string refusal = probe_testing::capture_error_message<ProbeError>(
      [&] { prepare_evidence_store(settings); });
  // Then: refuse evidence creation outside its parent.
  REQUIRE_MESSAGE(
      refusal.starts_with(
          "CPU-roof evidence root must be a pre-existing directory: "),
      "evidence preflight must reject a symbolic-link ancestor");
  REQUIRE_MESSAGE(
      !std::filesystem::exists(outside / "new"),
      "evidence preflight must not create directories through a symbolic link");
}

TEST_CASE("Should refuse evidence root traversal through a symbolic link when "
          "path contains parent traversal") {
  // Given: a repository evidence directory and symlinks pointing outside it.
  TemporaryDirectory directory;
  const auto fixture =
      probe_testing::prepare_symlink_traversal_fixture(directory.path());
  ProbeSettings existing_outside_settings{"symlink-dotdot-test",
                                          fixture.repository,
                                          fixture.repository / "probe",
                                          fixture.repository / "report.json",
                                          fixture.existing_traversal,
                                          fixture.repository / "blas",
                                          fixture.repository / "temperature",
                                          {0},
                                          1,
                                          1,
                                          8,
                                          1,
                                          1,
                                          {8, 8, 8},
                                          4096};
  ProbeSettings missing_outside_settings = existing_outside_settings;
  missing_outside_settings.evidence_root = fixture.missing_traversal;
  // When: evidence preflight resolves both link/.. evidence roots.
  const std::string existing_refusal =
      probe_testing::capture_error_message<ProbeError>(
          [&] { prepare_evidence_store(existing_outside_settings); });
  const std::string missing_refusal =
      probe_testing::capture_error_message<ProbeError>(
          [&] { prepare_evidence_store(missing_outside_settings); });
  // Then: both paths refuse with the exact symlink-traversal message.
  CHECK(existing_refusal ==
        "CPU-roof evidence root must not traverse symbolic links");
  CHECK(missing_refusal ==
        "CPU-roof evidence root must not traverse symbolic links");
}

TEST_CASE("Should report exact command-line refusal messages when CPU roof "
          "options are unknown repeated or incomplete") {
  // Given: invalid CPU roof argument vectors.
  const auto parse = [](std::initializer_list<const char *> args) {
    return probe_testing::capture_command_line_error<CommandLineError>(
        parse_command_line, args);
  };
  // When: the CPU command-line parser validates each invalid invocation.
  const std::string unknown = parse({"cpu-roof-probe", "--zeta", "1"});
  const std::string duplicate =
      parse({"cpu-roof-probe", "--samples", "8", "--samples", "9"});
  const std::string incomplete = parse({"cpu-roof-probe", "--samples", "8"});
  // Then: each invalid invocation reports its exact literal refusal message.
  CHECK(unknown == "unknown CPU-roof option: --zeta");
  CHECK(duplicate == "duplicate CPU-roof option: --samples");
  CHECK(incomplete == "all CPU-roof measurement options are required");
}

TEST_CASE("Should emit diagnostic_cpu_roofs_v1 policy_id when CPU roof report "
          "is rendered") {
  // Given: a minimal CPU roof probe evidence payload with positive sample
  // rates.
  RoofProbeEvidence evidence{};
  evidence.session_id = "policy-id-check";
  evidence.settings.buffer_bytes = 64;
  evidence.compute.samples.durations_nanoseconds = {1};
  evidence.compute.samples.rates_per_second = {1.0};
  evidence.compute.samples.median_per_second = 1.0;
  evidence.bandwidth.samples.durations_nanoseconds = {1};
  evidence.bandwidth.samples.rates_per_second = {1.0};
  evidence.bandwidth.samples.median_per_second = 1.0;
  // When: the report JSON is rendered.
  const std::string rendered = render_report(evidence);
  // Then: the rendered report carries the schema-pinned policy_id.
  CHECK(rendered.find("\"policy_id\":\"diagnostic_cpu_roofs_v1\",") !=
        std::string::npos);
}

} // namespace
} // namespace kamerton::cpu_roof_probe
