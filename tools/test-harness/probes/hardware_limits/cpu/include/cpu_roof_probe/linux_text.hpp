#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

// Same Linux text/unsigned parsing for topology, identity and fitness sources.
[[nodiscard]] inline std::string
read_linux_text(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) {
    throw ProbeError("cannot read required Linux CPU file: " + path.string());
  }
  std::ostringstream contents;
  std::string line;
  while (std::getline(input, line)) {
    contents << line << '\n';
  }
  if (!input.eof()) {
    throw ProbeError("cannot read complete Linux CPU file: " + path.string());
  }
  std::string result = contents.str();
  while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
    result.pop_back();
  }
  return result;
}

struct LinuxUnsignedSource final {
  std::string_view text;
  std::string_view label;
};

[[nodiscard]] inline std::uint64_t
parse_linux_unsigned(const LinuxUnsignedSource source) {
  std::uint64_t value = 0;
  const auto [position, error] = std::from_chars(
      source.text.data(), source.text.data() + source.text.size(), value);
  if (error != std::errc{} ||
      position != source.text.data() + source.text.size()) {
    throw ProbeError("invalid numeric Linux CPU source: " +
                     std::string(source.label));
  }
  return value;
}

struct SwapPagingCounters final {
  std::uint64_t pages_in;
  std::uint64_t pages_out;
};

namespace detail {

inline void assign_vmstat_counter(std::istringstream &line_stream,
                                  const std::string_view label,
                                  std::optional<std::uint64_t> &target) {
  if (target.has_value()) {
    throw ProbeError("duplicate Linux /proc/vmstat counter: " +
                     std::string(label));
  }
  std::string token;
  std::string extra;
  if (!(line_stream >> token) || (line_stream >> extra)) {
    throw ProbeError("invalid Linux /proc/vmstat counter: " +
                     std::string(label));
  }
  target = parse_linux_unsigned({.text = token, .label = label});
}

} // namespace detail

[[nodiscard]] inline SwapPagingCounters
parse_proc_vmstat_paging(const std::string_view contents) {
  std::optional<std::uint64_t> pages_in;
  std::optional<std::uint64_t> pages_out;
  std::istringstream stream{std::string(contents)};
  std::string line;
  while (std::getline(stream, line)) {
    std::istringstream line_stream(line);
    std::string key;
    if (!(line_stream >> key)) {
      continue;
    }
    if (key == "pswpin") {
      detail::assign_vmstat_counter(line_stream, key, pages_in);
    } else if (key == "pswpout") {
      detail::assign_vmstat_counter(line_stream, key, pages_out);
    }
  }
  if (!pages_in.has_value() || !pages_out.has_value()) {
    throw ProbeError(
        "Linux /proc/vmstat omitted required swap paging counters");
  }
  return SwapPagingCounters{
      .pages_in = *pages_in,
      .pages_out = *pages_out,
  };
}

[[nodiscard]] inline std::array<std::uint64_t, proc_stat_cpu_counter_count>
parse_proc_stat_cpu_line(const std::string_view line) {
  std::istringstream stream{std::string(line)};
  std::string label;
  if (!(stream >> label) || label != "cpu") {
    throw ProbeError("Linux /proc/stat missing aggregate cpu row");
  }
  std::array<std::uint64_t, proc_stat_cpu_counter_count> counters{};
  for (std::size_t index = 0; index < proc_stat_cpu_counter_count; ++index) {
    std::string token;
    if (!(stream >> token)) {
      throw ProbeError(
          "Linux /proc/stat aggregate cpu row lacks eight counters");
    }
    counters[index] = parse_linux_unsigned({
        .text = token,
        .label = "CPU usage counter",
    });
  }
  return counters;
}

[[nodiscard]] inline SwapPagingCounters
read_proc_vmstat_paging(const std::filesystem::path &path) {
  return parse_proc_vmstat_paging(read_linux_text(path));
}

} // namespace kamerton::cpu_roof_probe
