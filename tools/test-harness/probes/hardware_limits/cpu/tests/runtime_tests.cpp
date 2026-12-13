#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/fitness.hpp"
#include "cpu_roof_probe/identity.hpp"
#include "cpu_roof_probe/measurements.hpp"
#include "doctest/doctest.h"
#include "publication.hpp"
#include "publication_test_support.hpp"
#include <array>
#include <cerrno>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace kamerton::cpu_roof_probe {
namespace {
using CpuCounters = std::array<std::uint64_t, proc_stat_cpu_counter_count>;

constexpr CpuCounters kBaselineCpuCounters{1000, 0, 500, 20000, 1000, 0, 0, 0};

FitnessSample make_fitness_sample(
    std::uint32_t sample_index, double load_average_1m,
    std::uint64_t temperature_mc, std::uint64_t memory_available_kib,
    std::uint64_t swap_free_kib, const CpuCounters &counters = {},
    std::uint64_t swap_pages_in = 10, std::uint64_t swap_pages_out = 20) {
  return FitnessSample{
      sample_index,
      sample_index == 0 ? 0ULL : fitness_preflight_interval_nanoseconds,
      load_average_1m,
      temperature_mc,
      100'000,
      memory_available_kib,
      4096,
      swap_free_kib,
      counters,
      swap_pages_in,
      swap_pages_out,
  };
}

FitnessSample make_paging_sample(std::uint32_t sample_index,
                                 std::uint64_t swap_free_kib,
                                 std::uint64_t swap_pages_in,
                                 std::uint64_t swap_pages_out) {
  CpuCounters counters = kBaselineCpuCounters;
  counters[0] += static_cast<std::uint64_t>(sample_index) * 10;
  counters[2] += static_cast<std::uint64_t>(sample_index) * 5;
  counters[3] += static_cast<std::uint64_t>(sample_index) * 985;
  return make_fitness_sample(sample_index, 0.2, 50'000, 90'000, swap_free_kib,
                             counters, swap_pages_in, swap_pages_out);
}

void *advised_address = nullptr;
int refuse_memory_advice(void *address, std::size_t, int) {
  advised_address = address;
  errno = EINVAL;
  return -1;
}
class EnvironmentValue final {
public:
  EnvironmentValue(const char *name, const char *value) : name_(name) {
    if (const char *prior = std::getenv(name)) {
      previous_ = prior;
    }
    REQUIRE(::setenv(name, value, 1) == 0);
  }
  ~EnvironmentValue() {
    if (previous_) {
      static_cast<void>(::setenv(name_, previous_->c_str(), 1));
    } else {
      static_cast<void>(::unsetenv(name_));
    }
  }
  EnvironmentValue(const EnvironmentValue &) = delete;
  EnvironmentValue &operator=(const EnvironmentValue &) = delete;

private:
  const char *name_;
  std::optional<std::string> previous_;
};

TEST_CASE("Should require the exact OpenMP environment when validating the "
          "external launch") {
  // Given: the actual production getenv validator and its lowercase control.
  ProbeSettings settings{};
  settings.thread_count = 2;
  settings.selected_cpus = {2, 3};
  const EnvironmentValue threads("OMP_NUM_THREADS", "2");
  const EnvironmentValue dynamic("OMP_DYNAMIC", "false");
  const EnvironmentValue binding("OMP_PROC_BIND", "true");
  const EnvironmentValue places("OMP_PLACES", "{2},{3}");
  REQUIRE_NOTHROW(require_thread_launch_environment(settings));
  const std::array<std::array<const char *, 3>, 4> controls{
      {{"OMP_NUM_THREADS", "1", "2"},
       {"OMP_DYNAMIC", "FALSE", "false"},
       {"OMP_PROC_BIND", "TRUE", "true"},
       {"OMP_PLACES", "cores", "{2},{3}"}}};
  // When: exactly one expected field is wrong, then absent.
  for (const auto &[name, wrong, restored] : controls) {
    CAPTURE(name);
    REQUIRE(::setenv(name, wrong, 1) == 0);
    CHECK_THROWS_WITH_AS(
        require_thread_launch_environment(settings),
        (std::string("launch environment must bind ") + name + "=" + restored)
            .c_str(),
        ProbeError);
    REQUIRE(::unsetenv(name) == 0);
    CHECK_THROWS_AS(require_thread_launch_environment(settings), ProbeError);
    REQUIRE(::setenv(name, restored, 1) == 0);
  }
  // Then: the restored exact launch is accepted, not a Python-only stand-in.
  CHECK_NOTHROW(require_thread_launch_environment(settings));
}

TEST_CASE("Should reject loaded-runtime snapshots when an independent binding "
          "condition fails") {
  // Given: a valid snapshot; production supplies the actual omp_get_* values.
  ProbeSettings settings{};
  settings.thread_count = 2;
  REQUIRE_NOTHROW(require_thread_runtime_binding(settings, {true, false, 2}));
  // When: each independently planted runtime guard violation is validated.
  // Then: its own guard fires, not an earlier term.
  for (const auto &state : std::array<ThreadRuntimeState, 3>{
           {{false, false, 2}, {true, true, 2}, {true, false, 1}}}) {
    CHECK_THROWS_WITH_AS(
        require_thread_runtime_binding(settings, state),
        "loaded OpenMP runtime did not retain explicit launch-time binding",
        ProbeError);
  }
}

TEST_CASE(
    "Should preserve an existing destination when the proc fallback collides") {
  // Given: the forced fallback path and incumbent bytes.
  hardware_limits::testing::TemporaryDirectory directory;
  const auto report = directory.path() / "report.json";
  hardware_limits::testing::write_text(report, "incumbent");
  // When: the proc-descriptor fallback reaches the occupied destination.
  // Then: fallback-specific EEXIST refuses without replacing those bytes.
  CHECK_THROWS_AS(
      hardware_limits::testing::publish_new_file_with_proc_descriptor_link(
          report, "challenger"),
      std::runtime_error);
  CHECK(hardware_limits::testing::read_text(report) == "incumbent");
}

TEST_CASE("Should reject an ordinary temperature file when sensor sampling is "
          "prepared") {
  // Given: a readable static stand-in outside sysfs, not a real sensor claim.
  hardware_limits::testing::TemporaryDirectory directory;
  ProbeSettings settings{};
  settings.temperature_sensor_path = directory.path() / "temp1_input";
  hardware_limits::testing::write_text(settings.temperature_sensor_path,
                                       "50000");
  // When: production prepares sustained sampling from the ordinary file.
  // Then: the sensor guard refuses before any sustained sleep.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(collect_sustained_fitness_preflight(settings)),
      "CPU fitness temperature source must be a sysfs device temperature "
      "attribute",
      ProbeError);
}

TEST_CASE("Should name the failing condition and value when one CPU preflight "
          "boundary is crossed") {
  // Given: single-dimension breaches for temperature, memory, and CPU busy.
  const std::array<std::pair<FitnessSample, std::string_view>, 2> exact_cases{{
      {{1, 0, 0.5, 80'001, 100'000, 90'000, 4096, 2048, {}, 10, 20},
       "sustained CPU fitness preflight failed at sample 1: "
       "temperature=80001mC"},
      {{2, 0, 0.5, 50'000, 100'000, 79'999, 4096, 2048, {}, 10, 20},
       "sustained CPU fitness preflight failed at sample 2: "
       "memory=79999/100000KiB"},
  }};
  const FitnessSample previous =
      make_fitness_sample(0, 6.0, 50'000, 90'000, 2048, kBaselineCpuCounters);
  const FitnessSample busy_breach = make_fitness_sample(
      1, 0.2, 50'000, 90'000, 2048, {1200, 0, 550, 20750, 1000, 0, 0, 0});
  // When: preflight formats the failure message for each single breach.
  const std::string busy_message = format_preflight_failure_message(
      busy_breach.sample_index, busy_breach, &previous, &previous);
  // Then: each message names only its breaching condition and observed value.
  for (const auto &[sample, expected] : exact_cases) {
    CHECK(format_preflight_failure_message(sample.sample_index, sample) ==
          expected);
  }
  CHECK(busy_message.find("sample 1: cpu_busy=25%") != std::string::npos);
  CHECK(busy_message.find("temperature=") == std::string::npos);
  CHECK(busy_message.find("memory=") == std::string::npos);
  CHECK(busy_message.find("swap_paging=") == std::string::npos);
}

TEST_CASE("Should name every failing condition including swap paging deltas "
          "when multiple CPU preflight checks fail") {
  // Given: a sample breaching CPU busy, temperature, memory, and swap paging.
  const FitnessSample baseline = make_fitness_sample(
      0, 0.2, 50'000, 90'000, 2048, kBaselineCpuCounters, 10, 20);
  const FitnessSample combined =
      make_fitness_sample(1, 2.25, 85'000, 70'000, 2048,
                          {1300, 0, 500, 20700, 1000, 0, 0, 0}, 14, 29);
  // When: preflight formats the combined failure message.
  const std::string combined_message =
      format_preflight_failure_message(1, combined, &baseline, &baseline);
  // Then: all four failures appear with exact paging deltas.
  for (const std::string_view token : std::array<std::string_view, 4>{
           "cpu_busy=30%",
           "temperature=85000mC",
           "memory=70000/100000KiB",
           "swap_paging=pswpin=+4,pswpout=+9",
       }) {
    CAPTURE(token);
    CHECK(combined_message.find(token) != std::string::npos);
  }
}

TEST_CASE("Should distinguish an absent BF16 entrypoint when requested library "
          "symbols differ") {
  // Given: the already loaded C library as an explicit non-BLAS stand-in.
  // No mathematical entrypoint is called and no roof observation is made.
  ProbeSettings settings{};
  settings.blas_library_path =
      hardware_limits::loaded_library_path(&std::malloc);
  settings.operand_format = "bf16";
  settings.matrix = {1, 1, 1};
  RuntimeIdentity runtime{};
  // When: production resolves the missing requested BF16 symbol.
  try {
    static_cast<void>(measure_compute(settings, runtime));
    FAIL("missing BF16 entrypoint was admitted");
  } catch (const hardware_limits::CapabilityRefusal &error) {
    CHECK(error.reason() == "bf16_cblas_entrypoint_unavailable");
  }
  // Then: another missing symbol is a failure, not an honest BF16 refusal.
  settings.operand_format = "fp32";
  CHECK_THROWS_WITH_AS(static_cast<void>(measure_compute(settings, runtime)),
                       "OpenBLAS omits required symbol: cblas_sgemm",
                       ProbeError);
}

TEST_CASE(
    "Should release the actual mapped buffer when requested advice fails") {
  // Given: the actual OS page extent and a deterministic syscall stand-in.
  const long queried_page_bytes = ::sysconf(_SC_PAGESIZE);
  REQUIRE(queried_page_bytes > 0);
  const auto page_bytes = static_cast<std::size_t>(queried_page_bytes);
  advised_address = nullptr;
  // When: the real allocation reaches its advice guard, without timing/copying.
  CHECK_THROWS_AS(
      testing::allocate_bandwidth_buffer(page_bytes, refuse_memory_advice),
      ProbeError);
  REQUIRE(advised_address != nullptr);
  // Then: constructor failure unmapped that exact allocation rather than
  // leaking it.
  unsigned char residency = 0;
  const int observed = ::mincore(advised_address, page_bytes, &residency);
  const int observed_error = errno;
  CHECK(observed == -1);
  CHECK(observed_error == ENOMEM);
}

TEST_CASE("Should reject every unfit fitness dimension when one preflight "
          "boundary is crossed") {
  // Given: a known-idle sample with high load average (diagnostic only) and
  // boundary breaches on CPU busy, temperature, memory, and swap.
  const FitnessSample baseline =
      make_fitness_sample(0, 8.5, 80'000, 80'000, 4096, kBaselineCpuCounters);
  // 50 busy ticks out of 1000 total = exact 5.00% (idle + iowait excluded).
  const FitnessSample exact_five_percent = make_fitness_sample(
      1, 12.0, 80'000, 80'000, 4096, {1040, 0, 510, 20900, 1050, 0, 0, 0});
  // 51 busy ticks out of 1000 total = 5.10% (> 5%).
  const FitnessSample genuinely_busy = make_fitness_sample(
      1, 0.1, 80'000, 80'000, 4096, {1041, 0, 510, 20899, 1050, 0, 0, 0});
  // 51 steal ticks out of 1000 total = 5.10% (steal counts as busy).
  const FitnessSample high_steal = make_fitness_sample(
      1, 0.1, 80'000, 80'000, 4096, {1000, 0, 500, 20949, 1000, 0, 0, 51});
  // Regressed counter is unassessable, never idle.
  const FitnessSample regressed = make_fitness_sample(
      1, 0.1, 80'000, 80'000, 4096, {999, 0, 500, 20950, 1000, 0, 0, 0});
  FitnessSample high_temperature = exact_five_percent;
  high_temperature.cpu_temperature_millicelsius = 80'001;
  FitnessSample low_memory = exact_five_percent;
  low_memory.memory_available_kibibytes = 79'999;
  // When: preflight fitness checks known-idle, genuinely busy, and other
  // limits.
  const bool fit_admitted = fitness_sample_passes_preflight(exact_five_percent);
  const bool idle_boundary_ok =
      cpu_busy_window_is_idle(baseline, exact_five_percent);
  const bool busy_rejected = !cpu_busy_window_is_idle(baseline, genuinely_busy);
  const bool steal_rejected = !cpu_busy_window_is_idle(baseline, high_steal);
  const bool regressed_rejected = !cpu_busy_window_is_idle(baseline, regressed);
  const bool temperature_admitted =
      fitness_sample_passes_preflight(high_temperature);
  const bool memory_admitted = fitness_sample_passes_preflight(low_memory);
  // Then: high loadavg on an idle host passes; busy/steal/regressed fail.
  REQUIRE_MESSAGE(fit_admitted,
                  "known-idle host with high loadavg must pass preflight");
  REQUIRE_MESSAGE(idle_boundary_ok,
                  "exact 5% /proc/stat CPU busy must remain admissible");
  REQUIRE_MESSAGE(busy_rejected,
                  "genuinely busy CPU window (>5%) must be rejected");
  REQUIRE_MESSAGE(steal_rejected,
                  "steal ticks count toward CPU busy and must be rejected");
  REQUIRE_MESSAGE(regressed_rejected,
                  "regressed /proc/stat counters are unassessable, never idle");
  REQUIRE_MESSAGE(!temperature_admitted,
                  "CPU fitness must reject excessive temperature");
  REQUIRE_MESSAGE(!memory_admitted,
                  "CPU fitness must reject low available memory");
}

TEST_CASE("Should admit stale used swap when vmstat paging counters stay "
          "constant") {
  // Given: a host with pre-existing swap occupancy and unchanged pswpin/pswpout
  // counters across preflight and postflight samples.
  const FitnessSample baseline = make_paging_sample(0, 1024, 12, 1276);
  const FitnessSample later = make_paging_sample(4, 1024, 12, 1276);
  // When: fitness checks evaluate the stale-swap sample and paging window.
  const bool sample_ok = fitness_sample_passes_preflight(later);
  const bool paging_quiet = swap_paging_window_is_quiet(baseline, later);
  // Then: stale swap occupancy is observation-only and passes with zero paging.
  CHECK(sample_ok);
  CHECK(paging_quiet);
}

TEST_CASE("Should refuse swap paging and name exact deltas when pswpin or "
          "pswpout moves") {
  // Given: a baseline sample and windows where pswpin rises, pswpout rises, or
  // pswpin regresses.
  const FitnessSample baseline = make_paging_sample(0, 2048, 10, 20);
  const std::array<std::pair<FitnessSample, std::string_view>, 3> movements{{
      {make_paging_sample(1, 2048, 13, 20),
       "sustained CPU fitness preflight failed at sample 1: "
       "swap_paging=pswpin=+3,pswpout=0"},
      {make_paging_sample(2, 2048, 10, 27),
       "sustained CPU fitness preflight failed at sample 2: "
       "swap_paging=pswpin=0,pswpout=+7"},
      {make_paging_sample(3, 2048, 8, 20),
       "sustained CPU fitness preflight failed at sample 3: "
       "swap_paging=pswpin=-2,pswpout=0"},
  }};
  // When: the no-paging check and failure formatter evaluate each movement.
  // Then: every counter movement refuses fail-closed and names exact deltas.
  const FitnessSample *previous = &baseline;
  for (const auto &[sample, expected] : movements) {
    CHECK(!swap_paging_window_is_quiet(baseline, sample));
    CHECK(format_preflight_failure_message(sample.sample_index, sample,
                                           previous, &baseline) == expected);
    previous = &sample;
  }
}

TEST_CASE("Should refuse malformed or unreadable vmstat when reading swap "
          "paging counters") {
  // Given: a valid vmstat file, missing/directory paths, and malformed texts.
  hardware_limits::testing::TemporaryDirectory directory;
  const auto valid_file = directory.path() / "vmstat";
  hardware_limits::testing::write_text(
      valid_file, "nr_free_pages 42\npswpin 15\npswpout 9001\n");
  // When: the production vmstat reader parses valid and broken inputs.
  const SwapPagingCounters valid = read_proc_vmstat_paging(valid_file);
  // Then: valid vmstat parses both counters; unreadable/malformed refuse.
  CHECK(valid.pages_in == 15);
  CHECK(valid.pages_out == 9001);
  CHECK_THROWS_AS(
      static_cast<void>(read_proc_vmstat_paging(directory.path() / "missing")),
      ProbeError);
  CHECK_THROWS_AS(static_cast<void>(read_proc_vmstat_paging(directory.path())),
                  ProbeError);
  for (const std::string_view bad : std::array<std::string_view, 6>{
           "",
           "pswpout 10\n",
           "pswpin 10\n",
           "pswpin 10\npswpin 11\npswpout 0\n",
           "pswpin -1\npswpout 0\n",
           "pswpin 10 extra\npswpout 0\n",
       }) {
    CHECK_THROWS_AS(static_cast<void>(parse_proc_vmstat_paging(bad)),
                    ProbeError);
  }
}

TEST_CASE("Should parse valid aggregate proc stat cpu lines when malformed "
          "rows are rejected") {
  // Given: a valid Linux /proc/stat aggregate cpu row with guest counters.
  constexpr std::string_view valid_row = "cpu  100 20 30 4000 50 6 7 8 9 10";
  // When: the aggregate cpu row is parsed.
  const auto parsed = parse_proc_stat_cpu_line(valid_row);
  // Then: only the first eight counters are retained without guest double
  // count, and per-core or truncated rows refuse.
  REQUIRE(parsed ==
          std::array<std::uint64_t, 8>{100, 20, 30, 4000, 50, 6, 7, 8});
  hardware_limits::testing::require_throws_error<ProbeError>(
      [] {
        static_cast<void>(parse_proc_stat_cpu_line("cpu0 1 2 3 4 5 6 7 8"));
      },
      "per-core cpu0 row must be rejected");
  hardware_limits::testing::require_throws_error<ProbeError>(
      [] { static_cast<void>(parse_proc_stat_cpu_line("cpu 1 2 3 4 5 6 7")); },
      "truncated cpu row must be rejected");
}
} // namespace
} // namespace kamerton::cpu_roof_probe
