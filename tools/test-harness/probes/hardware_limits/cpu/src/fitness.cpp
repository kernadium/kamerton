#include "cpu_roof_probe/fitness.hpp"

#include <ctime>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/linux_text.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

constexpr std::string_view cpu_usage_source = "/proc/stat";
constexpr std::string_view cpu_usage_visibility =
    "linux_proc_stat_aggregate_cpu_first_eight_counters_whole_host";
constexpr std::string_view load_source = "/proc/loadavg";
constexpr std::string_view load_visibility =
    "linux_proc_loadavg_as_exposed_in_current_container_host_relationship_"
    "unverified";
constexpr std::string_view memory_source = "/proc/meminfo";
constexpr std::string_view swap_paging_source = "/proc/vmstat";
constexpr std::string_view swap_paging_visibility =
    "linux_proc_vmstat_pswpin_pswpout_whole_host";
constexpr std::string_view process_visibility =
    "current_linux_pid_namespace_only";
constexpr std::string_view publication_scope =
    "diagnostic_only_host_competitor_absence_unassessable";
constexpr std::size_t proc_stat_idle_index = 3;
constexpr std::size_t proc_stat_iowait_index = 4;

struct MemorySnapshot final {
  std::uint64_t total_kibibytes;
  std::uint64_t available_kibibytes;
  std::uint64_t swap_total_kibibytes;
  std::uint64_t swap_free_kibibytes;
};

[[nodiscard]] std::uint64_t monotonic_nanoseconds() {
  struct timespec value{};
  if (::clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
    throw ProbeError("cannot read monotonic clock for CPU fitness sampling");
  }
  return (static_cast<std::uint64_t>(value.tv_sec) * 1'000'000'000U) +
         static_cast<std::uint64_t>(value.tv_nsec);
}

void sleep_until(const std::uint64_t target_nanoseconds) {
  const struct timespec target{
      .tv_sec = static_cast<time_t>(target_nanoseconds / 1'000'000'000U),
      .tv_nsec = static_cast<long>(target_nanoseconds % 1'000'000'000U),
  };
  int result = 0;
  while ((result = ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target,
                                     nullptr)) == EINTR) {
  }
  if (result != 0) {
    const std::error_code error(result, std::generic_category());
    throw ProbeError("cannot wait for sustained CPU fitness sample: " +
                     error.message());
  }
}

[[nodiscard]] std::uint64_t
read_unsigned_text(const std::filesystem::path &path,
                   const std::string_view label) {
  std::ifstream input(path);
  std::string text;
  if (!(input >> text)) {
    throw ProbeError("cannot read CPU fitness source " + std::string(label) +
                     ": " + path.string());
  }
  input >> std::ws;
  if (!input.eof()) {
    throw ProbeError("CPU fitness source contains trailing data: " +
                     path.string());
  }
  return parse_linux_unsigned({
      .text = text,
      .label = label,
  });
}

[[nodiscard]] MemorySnapshot read_memory_snapshot() {
  std::ifstream input{std::string(memory_source)};
  if (!input) {
    throw ProbeError("cannot read Linux memory fitness source");
  }
  std::array<std::uint64_t, 4> values{};
  std::array<bool, 4> found{};
  constexpr std::array<std::string_view, 4> names = {
      "MemTotal",
      "MemAvailable",
      "SwapTotal",
      "SwapFree",
  };
  std::string line;
  while (std::getline(input, line)) {
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    const std::string_view name(line.data(), colon);
    for (std::size_t index = 0; index < names.size(); ++index) {
      if (name != names[index]) {
        continue;
      }
      std::istringstream value_stream(line.substr(colon + 1));
      std::string unit;
      if (!(value_stream >> values[index] >> unit) || unit != "kB") {
        throw ProbeError("invalid Linux memory fitness field: " +
                         std::string(name));
      }
      found[index] = true;
    }
  }
  if (!input.eof() ||
      !std::ranges::all_of(found, [](const bool value) { return value; })) {
    throw ProbeError("Linux memory fitness source omitted a required field");
  }
  return MemorySnapshot{
      .total_kibibytes = values[0],
      .available_kibibytes = values[1],
      .swap_total_kibibytes = values[2],
      .swap_free_kibibytes = values[3],
  };
}

[[nodiscard]] double read_load_average() {
  std::array<double, 1> load{};
  if (::getloadavg(load.data(), static_cast<int>(load.size())) != 1 ||
      !std::isfinite(load[0]) || load[0] < 0.0) {
    throw ProbeError(
        "cannot read a finite Linux one-minute load average for fitness");
  }
  return load[0];
}

[[nodiscard]] std::array<std::uint64_t, proc_stat_cpu_counter_count>
read_proc_stat_counters() {
  std::ifstream input{std::string(cpu_usage_source)};
  std::string line;
  if (!input || !std::getline(input, line)) {
    throw ProbeError("cannot read Linux CPU usage fitness source /proc/stat");
  }
  return parse_proc_stat_cpu_line(line);
}

[[nodiscard]] FitnessSample
collect_sample(const std::uint32_t index, const std::uint64_t start_nanoseconds,
               const std::filesystem::path &temperature_source) {
  const std::uint64_t observed_nanoseconds = monotonic_nanoseconds();
  const MemorySnapshot memory = read_memory_snapshot();
  const SwapPagingCounters paging =
      read_proc_vmstat_paging(std::filesystem::path(swap_paging_source));
  return FitnessSample{
      .sample_index = index,
      .elapsed_nanoseconds = observed_nanoseconds - start_nanoseconds,
      .load_average_1m = read_load_average(),
      .cpu_temperature_millicelsius =
          read_unsigned_text(temperature_source, "CPU temperature"),
      .memory_total_kibibytes = memory.total_kibibytes,
      .memory_available_kibibytes = memory.available_kibibytes,
      .swap_total_kibibytes = memory.swap_total_kibibytes,
      .swap_free_kibibytes = memory.swap_free_kibibytes,
      .cpu_stat_counters = read_proc_stat_counters(),
      .swap_pages_in = paging.pages_in,
      .swap_pages_out = paging.pages_out,
  };
}

[[nodiscard]] std::uint64_t absolute_difference(const std::uint64_t left,
                                                const std::uint64_t right) {
  return left >= right ? left - right : right - left;
}

[[nodiscard]] bool memory_sample_is_fit(const FitnessSample &sample) {
  return sample.memory_total_kibibytes > 0 &&
         sample.memory_available_kibibytes <= sample.memory_total_kibibytes &&
         static_cast<long double>(sample.memory_available_kibibytes) /
                 static_cast<long double>(sample.memory_total_kibibytes) >=
             static_cast<long double>(
                 minimum_available_memory_ratio_numerator) /
                 minimum_available_memory_ratio_denominator;
}

[[nodiscard]] std::string format_counter_delta(const std::uint64_t before,
                                               const std::uint64_t after) {
  if (after > before) {
    return "+" + std::to_string(after - before);
  }
  if (after < before) {
    return "-" + std::to_string(before - after);
  }
  return "0";
}

[[nodiscard]] std::string
format_swap_paging_failure(const FitnessSample &baseline,
                           const FitnessSample &later) {
  return "swap_paging=pswpin=" +
         format_counter_delta(baseline.swap_pages_in, later.swap_pages_in) +
         ",pswpout=" +
         format_counter_delta(baseline.swap_pages_out, later.swap_pages_out);
}

struct CpuBusyDelta final {
  bool valid;
  std::uint64_t busy_ticks;
  std::uint64_t total_ticks;
};

[[nodiscard]] CpuBusyDelta compute_cpu_busy_delta(const FitnessSample &earlier,
                                                  const FitnessSample &later) {
  std::array<std::uint64_t, proc_stat_cpu_counter_count> deltas{};
  unsigned __int128 total = 0;
  for (std::size_t index = 0; index < proc_stat_cpu_counter_count; ++index) {
    if (later.cpu_stat_counters[index] < earlier.cpu_stat_counters[index]) {
      return {.valid = false, .busy_ticks = 0, .total_ticks = 0};
    }
    deltas[index] =
        later.cpu_stat_counters[index] - earlier.cpu_stat_counters[index];
    total += deltas[index];
  }
  if (total == 0 || total > UINT64_MAX) {
    return {.valid = false, .busy_ticks = 0, .total_ticks = 0};
  }
  const unsigned __int128 idle_plus_iowait =
      static_cast<unsigned __int128>(deltas[proc_stat_idle_index]) +
      static_cast<unsigned __int128>(deltas[proc_stat_iowait_index]);
  return {
      .valid = true,
      .busy_ticks = static_cast<std::uint64_t>(total - idle_plus_iowait),
      .total_ticks = static_cast<std::uint64_t>(total),
  };
}

[[nodiscard]] std::string format_cpu_busy_failure(const FitnessSample &earlier,
                                                  const FitnessSample &later) {
  const CpuBusyDelta delta = compute_cpu_busy_delta(earlier, later);
  if (!delta.valid) {
    return "cpu_busy=unassessable";
  }
  const double percent = (static_cast<double>(delta.busy_ticks) * 100.0) /
                         static_cast<double>(delta.total_ticks);
  std::ostringstream stream;
  stream << "cpu_busy=" << percent << "% (" << delta.busy_ticks << "/"
         << delta.total_ticks << " ticks)";
  return stream.str();
}

[[nodiscard]] std::vector<std::string>
preflight_failure_reasons(const FitnessSample &sample,
                          const FitnessSample *previous,
                          const FitnessSample *baseline) {
  std::vector<std::string> reasons;
  if (previous != nullptr && !cpu_busy_window_is_idle(*previous, sample)) {
    reasons.push_back(format_cpu_busy_failure(*previous, sample));
  }
  if (sample.cpu_temperature_millicelsius >
      maximum_cpu_temperature_millicelsius) {
    reasons.push_back(
        "temperature=" + std::to_string(sample.cpu_temperature_millicelsius) +
        "mC");
  }
  if (!memory_sample_is_fit(sample)) {
    reasons.push_back(
        "memory=" + std::to_string(sample.memory_available_kibibytes) + "/" +
        std::to_string(sample.memory_total_kibibytes) + "KiB");
  }
  const FitnessSample *paging_baseline =
      baseline != nullptr ? baseline : previous;
  if (paging_baseline != nullptr &&
      !swap_paging_window_is_quiet(*paging_baseline, sample)) {
    reasons.push_back(format_swap_paging_failure(*paging_baseline, sample));
  }
  return reasons;
}

[[nodiscard]] std::filesystem::path
canonical_sysfs_temperature_source(const std::filesystem::path &sensor_path) {
  const std::filesystem::path temperature_source =
      std::filesystem::canonical(sensor_path);
  const auto relative = temperature_source.lexically_relative(
      std::filesystem::path("/sys/devices"));
  const std::string filename = temperature_source.filename().string();
  const bool temperature_name =
      filename == "temp" ||
      (filename.starts_with("temp") && filename.ends_with("_input"));
  if (!hardware_limits::is_repository_confined(relative) || !temperature_name ||
      !std::filesystem::is_regular_file(temperature_source)) {
    throw ProbeError("CPU fitness temperature source must be a sysfs device "
                     "temperature attribute");
  }
  return temperature_source;
}

} // namespace

bool cpu_busy_window_is_idle(const FitnessSample &earlier,
                             const FitnessSample &later) {
  const CpuBusyDelta delta = compute_cpu_busy_delta(earlier, later);
  if (!delta.valid) {
    return false;
  }
  const unsigned __int128 scaled_busy =
      static_cast<unsigned __int128>(delta.busy_ticks) * 100U;
  const unsigned __int128 allowed_busy =
      static_cast<unsigned __int128>(maximum_preflight_cpu_busy_percent) *
      static_cast<unsigned __int128>(delta.total_ticks);
  return scaled_busy <= allowed_busy;
}

bool swap_paging_window_is_quiet(const FitnessSample &baseline,
                                 const FitnessSample &later) {
  return later.swap_pages_in == baseline.swap_pages_in &&
         later.swap_pages_out == baseline.swap_pages_out;
}

bool fitness_sample_passes_preflight(const FitnessSample &sample) {
  return sample.cpu_temperature_millicelsius <=
             maximum_cpu_temperature_millicelsius &&
         memory_sample_is_fit(sample);
}

std::string format_preflight_failure_message(const std::uint32_t sample_index,
                                             const FitnessSample &sample,
                                             const FitnessSample *previous,
                                             const FitnessSample *baseline) {
  const std::vector<std::string> reasons =
      preflight_failure_reasons(sample, previous, baseline);
  std::string message = "sustained CPU fitness preflight failed at sample " +
                        std::to_string(sample_index);
  if (reasons.empty()) {
    return message;
  }
  message += ": ";
  for (std::size_t index = 0; index < reasons.size(); ++index) {
    if (index > 0) {
      message += ", ";
    }
    message += reasons[index];
  }
  return message;
}

FitnessEvidence
collect_sustained_fitness_preflight(const ProbeSettings &settings) {
  const std::filesystem::path temperature_source =
      canonical_sysfs_temperature_source(settings.temperature_sensor_path);
  FitnessScope scope{
      .cpu_usage_source = std::string(cpu_usage_source),
      .cpu_usage_visibility = std::string(cpu_usage_visibility),
      .load_source = std::string(load_source),
      .load_visibility = std::string(load_visibility),
      .memory_source = std::string(memory_source),
      .swap_paging_source = std::string(swap_paging_source),
      .swap_paging_visibility = std::string(swap_paging_visibility),
      .temperature_source_absolute_path = temperature_source,
      .process_visibility = std::string(process_visibility),
      .pid_namespace_identity =
          std::filesystem::read_symlink("/proc/self/ns/pid").string(),
      .publication_scope = std::string(publication_scope),
  };
  const std::uint64_t start_nanoseconds = monotonic_nanoseconds();
  std::vector<FitnessSample> samples;
  samples.reserve(fitness_preflight_sample_count);
  for (std::uint32_t index = 0; index < fitness_preflight_sample_count;
       ++index) {
    sleep_until(start_nanoseconds +
                (index * fitness_preflight_interval_nanoseconds));
    FitnessSample const sample =
        collect_sample(index, start_nanoseconds, temperature_source);
    const FitnessSample *previous = samples.empty() ? nullptr : &samples.back();
    const FitnessSample *baseline =
        samples.empty() ? nullptr : &samples.front();
    const bool idle_ok =
        previous == nullptr || cpu_busy_window_is_idle(*previous, sample);
    const bool paging_ok =
        baseline == nullptr || swap_paging_window_is_quiet(*baseline, sample);
    if (!fitness_sample_passes_preflight(sample) || !idle_ok || !paging_ok) {
      throw ProbeError(
          format_preflight_failure_message(index, sample, previous, baseline));
    }
    samples.push_back(sample);
  }
  return FitnessEvidence{
      .scope = std::move(scope),
      .preflight_start_monotonic_nanoseconds = start_nanoseconds,
      .preflight_samples = std::move(samples),
      .postflight_sample = {},
      .absolute_temperature_drift_millicelsius = 0,
      .postflight_limits_passed = false,
  };
}

void collect_fitness_postflight(FitnessEvidence &evidence) {
  if (evidence.preflight_samples.size() != fitness_preflight_sample_count) {
    throw ProbeError(
        "CPU fitness postflight requires a complete sustained preflight");
  }
  const FitnessSample &first_preflight = evidence.preflight_samples.front();
  const FitnessSample &last_preflight = evidence.preflight_samples.back();
  evidence.postflight_sample =
      collect_sample(fitness_preflight_sample_count,
                     evidence.preflight_start_monotonic_nanoseconds,
                     evidence.scope.temperature_source_absolute_path);
  evidence.absolute_temperature_drift_millicelsius = absolute_difference(
      last_preflight.cpu_temperature_millicelsius,
      evidence.postflight_sample.cpu_temperature_millicelsius);
  const FitnessSample &postflight = evidence.postflight_sample;
  evidence.postflight_limits_passed =
      postflight.cpu_temperature_millicelsius <=
          maximum_cpu_temperature_millicelsius &&
      evidence.absolute_temperature_drift_millicelsius <=
          maximum_cpu_temperature_drift_millicelsius &&
      memory_sample_is_fit(postflight) &&
      swap_paging_window_is_quiet(first_preflight, postflight);
}

} // namespace kamerton::cpu_roof_probe
