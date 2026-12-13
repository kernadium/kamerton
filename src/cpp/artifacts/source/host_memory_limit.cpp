#include "kamerton/artifacts/host_memory_limit.hpp"

#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace kamerton::artifacts {
namespace {

std::optional<std::uint64_t> unsigned_decimal(std::string_view text) {
  std::uint64_t value = 0U;
  const auto [end, error] = std::from_chars(text.begin(), text.end(), value);
  if (error != std::errc{} || end != text.end()) {
    return std::nullopt;
  }
  return value;
}

void select(std::optional<MaterializationLimit> &limit, std::uint64_t bytes,
            std::string source) {
  if (!limit.has_value() || bytes < limit->bytes) {
    limit = MaterializationLimit{.bytes = bytes, .source = std::move(source)};
  }
}

std::string unescape_mount(std::string value) {
  for (const auto &[encoded, decoded] :
       std::array<std::pair<std::string_view, std::string_view>, 4U>{
           {
               {"\\040", " "},
               {"\\011", "\t"},
               {"\\012", "\n"},
               {"\\134", "\\"},
           },
       }) {
    std::size_t position = 0U;
    while ((position = value.find(encoded, position)) != std::string::npos) {
      value.replace(position, encoded.size(), decoded);
      position += decoded.size();
    }
  }
  return value;
}

std::optional<std::pair<std::filesystem::path, std::filesystem::path>>
cgroup_directories(const std::string &mount, std::string_view process) {
  const auto separator = mount.find(" - cgroup2 ");
  if (separator == std::string::npos) {
    return std::nullopt;
  }
  std::istringstream fields(mount.substr(0U, separator));
  std::vector<std::string> words;
  for (std::string word; fields >> word;) {
    words.push_back(std::move(word));
  }
  if (words.size() < 5U) {
    return std::nullopt;
  }
  auto mount_root = unescape_mount(words[3U]);
  if (mount_root == "/") {
    mount_root.clear();
  }
  const auto root =
      std::filesystem::path(unescape_mount(words[4U])).lexically_normal();
  const auto prefix = mount_root + "/";
  if (process != mount_root && !process.starts_with(prefix)) {
    return std::nullopt; // An unrelated bind mount is not this process's limit.
  }
  auto current = root;
  if (process.starts_with(prefix)) {
    const auto relative =
        std::filesystem::path(process.substr(prefix.size())).lexically_normal();
    if (relative.is_absolute() || relative.string().starts_with("..")) {
      return std::nullopt;
    }
    current /= relative;
  }
  return std::pair{root, current};
}

void cgroup_ancestors(std::optional<MaterializationLimit> &limit,
                      const std::string &mount, std::string_view process) {
  const auto directories = cgroup_directories(mount, process);
  if (!directories.has_value()) {
    return;
  }
  const auto &root = directories->first;
  auto current = directories->second;
  for (;;) {
    const auto path = current / "memory.max";
    std::ifstream stream(path);
    std::string text;
    if (stream >> text) {
      if (const auto bytes = unsigned_decimal(text)) {
        select(limit, *bytes, "runtime_query:" + path.string());
      }
    }
    if (current == root) {
      break;
    }
    current = current.parent_path();
  }
}

} // namespace

std::optional<MaterializationLimit>
query_host_materialization_limit(std::string_view proc_root) {
  std::optional<MaterializationLimit> limit;
  const std::filesystem::path proc(proc_root);
  std::ifstream meminfo(proc / "meminfo");
  std::string label;
  std::string count;
  std::string unit;
  while (meminfo >> label >> count >> unit) {
    if (label == "MemTotal:" && unit == "kB") {
      if (const auto kibibytes = unsigned_decimal(count);
          kibibytes && *kibibytes > 0U &&
          *kibibytes <= std::numeric_limits<std::uint64_t>::max() / 1024U) {
        select(limit, *kibibytes * 1024U, "runtime_query:MemTotal");
      }
      break;
    }
  }
  std::ifstream memberships(proc / "self/cgroup");
  for (std::string line; std::getline(memberships, line);) {
    if (line.starts_with("0::")) {
      std::ifstream mounts(proc / "self/mountinfo");
      for (std::string mount; std::getline(mounts, mount);) {
        cgroup_ancestors(limit, mount, std::string_view(line).substr(3U));
      }
      break;
    }
  }
  return limit;
}

} // namespace kamerton::artifacts
