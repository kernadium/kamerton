#include <sys/utsname.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/identity.hpp"
#include "cpu_roof_probe/linux_text.hpp"
#include "cpu_roof_probe/sha256.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

[[nodiscard]] std::string trim(std::string value) {
  const auto non_space = [](const unsigned char character) {
    return std::isspace(character) == 0;
  };
  value.erase(value.begin(), std::ranges::find_if(value, non_space));
  value.erase(
      std::ranges::find_if(value.rbegin(), value.rend(), non_space).base(),
      value.end());
  return value;
}

[[nodiscard]] std::uint32_t
parse_unsigned_32_file(const std::filesystem::path &path) {
  const std::uint64_t value = parse_linux_unsigned({
      .text = read_linux_text(path),
      .label = path.string(),
  });
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw ProbeError("Linux CPU topology exceeds unsigned 32-bit range: " +
                     path.string());
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::uint64_t cache_size_bytes(const std::string &text) {
  if (text.size() < 2) {
    throw ProbeError("invalid Linux cache size");
  }
  const std::uint64_t value = parse_linux_unsigned({
      .text = text.substr(0, text.size() - 1),
      .label = "cache size",
  });
  if (text.back() == 'K') {
    return value * 1024U;
  }
  if (text.back() == 'M') {
    return value * 1024U * 1024U;
  }
  throw ProbeError("unsupported Linux cache-size suffix");
}

[[nodiscard]] std::map<std::string, std::string> cpuinfo_fields() {
  std::ifstream input("/proc/cpuinfo");
  if (!input) {
    throw ProbeError("cannot read /proc/cpuinfo");
  }
  std::map<std::string, std::string> fields;
  std::string line;
  while (std::getline(input, line)) {
    const std::size_t separator = line.find(':');
    if (separator != std::string::npos) {
      fields.emplace(trim(line.substr(0, separator)),
                     trim(line.substr(separator + 1)));
    }
  }
  return fields;
}

[[nodiscard]] std::string
cpuinfo_value(const std::map<std::string, std::string> &fields,
              const std::initializer_list<const char *> candidate_names,
              const std::string_view label) {
  for (const char *name : candidate_names) {
    const auto found = fields.find(name);
    if (found != fields.end() && !found->second.empty()) {
      return found->second;
    }
  }
  throw ProbeError("/proc/cpuinfo omits a supported Linux CPU " +
                   std::string(label) + " identity field");
}

[[nodiscard]] bool is_numbered_node_name(const std::string &name) {
  return name.starts_with("node") && name.size() > 4 &&
         std::ranges::all_of(name.substr(4), [](const unsigned char value) {
           return value >= '0' && value <= '9';
         });
}

[[nodiscard]] std::vector<std::uint32_t> numa_node_ids() {
  return parse_cpu_list(read_linux_text("/sys/devices/system/node/online"));
}

[[nodiscard]] std::uint32_t numa_node_for_cpu(const std::uint32_t cpu) {
  const std::filesystem::path cpu_root =
      std::filesystem::path("/sys/devices/system/cpu") /
      ("cpu" + std::to_string(cpu));
  std::vector<std::uint32_t> nodes;
  for (const std::filesystem::directory_entry &entry :
       std::filesystem::directory_iterator(cpu_root)) {
    const std::string name = entry.path().filename().string();
    if (is_numbered_node_name(name)) {
      const std::uint64_t node = parse_linux_unsigned({
          .text = name.substr(4),
          .label = "CPU NUMA node",
      });
      if (node > std::numeric_limits<std::uint32_t>::max()) {
        throw ProbeError("CPU NUMA node exceeds unsigned 32-bit range");
      }
      nodes.push_back(static_cast<std::uint32_t>(node));
    }
  }
  if (nodes.size() != 1) {
    throw ProbeError("selected CPU must resolve to exactly one NUMA node");
  }
  return nodes.front();
}

[[nodiscard]] std::uint64_t
aggregate_last_level_cache_bytes(const std::vector<std::uint32_t> &cpus) {
  std::uint32_t maximum_level = 0;
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint64_t> caches;
  for (const std::uint32_t cpu : cpus) {
    const std::filesystem::path root =
        std::filesystem::path("/sys/devices/system/cpu") /
        ("cpu" + std::to_string(cpu)) / "cache";
    for (const std::filesystem::directory_entry &entry :
         std::filesystem::directory_iterator(root)) {
      if (!entry.is_directory() ||
          !entry.path().filename().string().starts_with("index")) {
        continue;
      }
      const std::uint32_t level =
          parse_unsigned_32_file(entry.path() / "level");
      const std::uint32_t id = parse_unsigned_32_file(entry.path() / "id");
      maximum_level = std::max(maximum_level, level);
      caches[{level, id}] =
          cache_size_bytes(read_linux_text(entry.path() / "size"));
    }
  }
  std::uint64_t total = 0;
  for (const auto &[key, bytes] : caches) {
    if (key.first == maximum_level) {
      total += bytes;
    }
  }
  if (maximum_level == 0 || total == 0) {
    throw ProbeError("cannot establish aggregate last-level-cache capacity");
  }
  return total;
}

} // namespace

CpuIdentity collect_cpu_identity(const ProbeSettings &settings) {
  struct utsname kernel_identity{};
  if (::uname(&kernel_identity) != 0) {
    throw ProbeError("cannot read Linux machine architecture");
  }
  const std::map<std::string, std::string> cpuinfo = cpuinfo_fields();
  const std::string flags =
      cpuinfo_value(cpuinfo, {"flags", "Features", "isa"}, "ISA-feature");
  std::set<std::pair<std::uint32_t, std::uint32_t>> cores;
  std::set<std::uint32_t> sockets;
  std::vector<CpuTopologyEntry> topology_entries;
  for (const std::uint32_t cpu : settings.selected_cpus) {
    const std::filesystem::path topology =
        std::filesystem::path("/sys/devices/system/cpu") /
        ("cpu" + std::to_string(cpu)) / "topology";
    const std::uint32_t core = parse_unsigned_32_file(topology / "core_id");
    const std::uint32_t socket =
        parse_unsigned_32_file(topology / "physical_package_id");
    cores.emplace(socket, core);
    sockets.insert(socket);
    topology_entries.push_back(CpuTopologyEntry{
        .cpu = cpu,
        .core_id = core,
        .package_id = socket,
        .numa_node_id = numa_node_for_cpu(cpu),
    });
  }
  const std::string online_text =
      read_linux_text("/sys/devices/system/cpu/online");
  const std::vector<std::uint32_t> online_cpus = parse_cpu_list(online_text);
  const std::vector<std::uint32_t> numa_nodes = numa_node_ids();
  const std::set<std::uint32_t> online_numa_nodes(numa_nodes.begin(),
                                                  numa_nodes.end());
  if (std::ranges::any_of(topology_entries, [&online_numa_nodes](
                                                const CpuTopologyEntry &entry) {
        return !online_numa_nodes.contains(entry.numa_node_id);
      })) {
    throw ProbeError(
        "selected CPU maps outside the online NUMA-node inventory");
  }
  return CpuIdentity{
      .vendor_id = cpuinfo_value(cpuinfo,
                                 {
                                     "vendor_id",
                                     "CPU implementer",
                                     "mvendorid",
                                     "Hardware",
                                     "machine",
                                     "platform",
                                 },
                                 "vendor"),
      .model_name = cpuinfo_value(cpuinfo,
                                  {
                                      "model name",
                                      "Model",
                                      "uarch",
                                      "cpu",
                                      "Processor",
                                      "Hardware",
                                      "machine",
                                  },
                                  "model"),
      .architecture = std::span(kernel_identity.machine).data(),
      .online_cpu_list = format_cpu_list(online_cpus),
      .allowed_cpu_list = current_process_affinity_cpu_list(),
      .selected_cpu_list = format_cpu_list(settings.selected_cpus),
      .selected_topology = std::move(topology_entries),
      .online_logical_cpu_count =
          static_cast<std::uint32_t>(online_cpus.size()),
      .selected_logical_cpu_count =
          static_cast<std::uint32_t>(settings.selected_cpus.size()),
      .selected_physical_core_count = static_cast<std::uint32_t>(cores.size()),
      .selected_socket_count = static_cast<std::uint32_t>(sockets.size()),
      .numa_node_list = format_cpu_list(numa_nodes),
      .numa_node_count = static_cast<std::uint32_t>(numa_nodes.size()),
      .aggregate_last_level_cache_bytes =
          aggregate_last_level_cache_bytes(settings.selected_cpus),
      .isa_flags = flags,
      .isa_flags_sha256 = sha256_text(flags),
  };
}

std::string format_cpu_list(const std::vector<std::uint32_t> &cpus) {
  if (cpus.empty()) {
    throw ProbeError("cannot format an empty CPU list");
  }
  std::ostringstream output;
  for (std::size_t index = 0; index < cpus.size();) {
    const std::uint32_t first = cpus[index];
    std::uint32_t last = first;
    while (index + 1 < cpus.size() && cpus[index + 1] == last + 1) {
      ++index;
      last = cpus[index];
    }
    if (output.tellp() > 0) {
      output << ',';
    }
    output << first;
    if (last != first) {
      output << '-' << last;
    }
    ++index;
  }
  return output.str();
}

} // namespace kamerton::cpu_roof_probe
