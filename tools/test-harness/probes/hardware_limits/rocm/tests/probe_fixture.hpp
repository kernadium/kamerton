#pragma once

#include "publication_test_support.hpp"
#include "roof_probe/identity.hpp"
#include "roof_probe/statistics.hpp"
#include "roof_probe/types.hpp"

namespace kamerton::roof_probe::testing {

struct ExecutableStoreFixture final {
  std::filesystem::path repository;
  std::filesystem::path executable;
  std::filesystem::path evidence_root;
};

[[nodiscard]] inline ExecutableStoreFixture
executable_store_fixture(const std::filesystem::path &base,
                         const std::string_view contents) {
  const auto repository = base / "repository";
  const auto executable = repository / "build" / "rocm-roof-probe";
  const auto evidence_root = repository / "evidence";
  std::filesystem::create_directories(executable.parent_path());
  std::filesystem::create_directory(evidence_root);
  kamerton::hardware_limits::testing::write_text(executable, contents);
  return {repository, executable, evidence_root};
}
[[nodiscard]] inline ExecutionBinding fixture_binding() {
  ExecutableIdentity executable{
      std::filesystem::path("/repo/probe"),
      "benchmarks/rocm-roof-probe/build/rocm-roof-probe",
      "benchmark-results/roofs/evidence/rocm-roof-probe/"
      "16f18392d0872d4f6240c6d9c8843c764e6fda3d2211cd0a370861b1671d3c9b",
      "16f18392d0872d4f6240c6d9c8843c764e6fda3d2211cd0a370861b1671d3c9b", 39};
  DeviceIdentity device{0,
                        "AMD Radeon Test Device",
                        "gfx1201",
                        "0000:03:00.0",
                        34'342'961'152,
                        4'194'304};
  RuntimeIdentity runtime{70'200'000,
                          70'200'000,
                          "5.2.0.70204-test",
                          "Clang",
                          "22.1.8",
                          "Release",
                          "test-kernel",
                          "little",
                          {"/fixture/libamdhip64.so", std::string(64, 'a'), 1},
                          {"/fixture/librocblas.so", std::string(64, 'b'), 2}};
  const std::string digest =
      execution_binding_digest(executable, device, runtime, "{}");
  return ExecutionBinding{std::move(executable), std::move(device),
                          std::move(runtime), digest, "{}"};
}

[[nodiscard]] inline RoofProbeEvidence fixture_evidence() {
  const std::vector<std::uint64_t> durations(8, 1'000'000);
  RawSampleSeries compute = derive_sample_series(1, 1, 2'000'000, durations);
  RawSampleSeries bandwidth = derive_sample_series(1, 1, 4'000'000, durations);
  ComputeMeasurement compute_measurement{
      std::move(compute),
      ComputeCorrectnessWitness{
          8, std::string(64, 'a'),
          std::vector<std::string>(8, std::string(64, 'a'))}};
  BandwidthMeasurement bandwidth_measurement{
      std::move(bandwidth),
      BandwidthCorrectnessWitness{
          8, std::string(64, 'a'),
          std::vector<std::string>(8, std::string(64, 'a'))}};
  return RoofProbeEvidence{
      "host-test",
      fixture_binding(),
      // KAT: neutral v1 measurement owner with fixture_binding()'s actual
      // execution digest, unlike the separate fixed-digest measurement KAT.
      "fe03e57a66e3e4429ac9736789d4e3b2cb09d24046bc12c928ea4d0ce97d1c4d",
      {100, 100, 100},
      2'000'000,
      std::move(compute_measurement),
      std::move(bandwidth_measurement)};
}

} // namespace kamerton::roof_probe::testing
