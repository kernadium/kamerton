#pragma once
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hardware_limits {
class ProbeError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
class CommandLineError final : public ProbeError {
public:
  using ProbeError::ProbeError;
};
class CapabilityRefusal final : public ProbeError {
public:
  CapabilityRefusal(std::string_view reason, const std::string &message)
      : ProbeError(message), reason_(reason) {}
  [[nodiscard]] const std::string &reason() const noexcept { return reason_; }

private:
  std::string reason_;
};
// contract: inherited standalone diagnostic policy; bounded diagnostic sample
// inventory, not a tolerance.
inline constexpr std::size_t minimum_sample_count = 8;
inline constexpr std::size_t maximum_sample_count = 64;
struct MatrixDimensions final {
  std::uint64_t rows;
  std::uint64_t columns;
  std::uint64_t contraction;
};

struct ExecutableIdentity final {
  std::filesystem::path executed_absolute_path;
  std::string executed_repository_relative_path;
  std::string evidence_repository_relative_path;
  std::string sha256;
  std::uint64_t byte_count;
};

struct RawSampleSeries final {
  std::uint32_t warmup_iterations;
  std::uint32_t iterations_per_sample;
  std::uint64_t work_per_iteration;
  std::vector<std::uint64_t> durations_nanoseconds;
  std::vector<double> rates_per_second;
  double median_per_second;
};
struct AuthenticatedFile final {
  std::filesystem::path canonical_path;
  std::string contents;
  std::string sha256;
  std::uint64_t byte_count;
};
[[nodiscard]] bool
is_repository_confined(const std::filesystem::path &relative);
[[nodiscard]] bool disjoint_cache_floor_satisfied(std::uint64_t buffer_bytes,
                                                  std::uint64_t cache_bytes);
[[nodiscard]] bool valid_session_id(std::string_view value);
[[nodiscard]] AuthenticatedFile
authenticate_file(const std::filesystem::path &source,
                  bool allow_proc_symlink = false);
void require_matching_file(const AuthenticatedFile &observed,
                           std::string_view digest, std::uint64_t byte_count);
void retain_bound_file(const std::filesystem::path &destination,
                       std::string_view digest, std::uint64_t byte_count,
                       const std::filesystem::path &source);
void retain_authenticated_file(const std::filesystem::path &destination,
                               const AuthenticatedFile &source);
[[nodiscard]] std::filesystem::path loaded_library_path(const void *address);
template <typename Function>
[[nodiscard]] std::filesystem::path loaded_library_path(Function symbol) {
  // contract: external ABI; POSIX dladdr requires the callable's object
  // representation. Read-only loaded-library identity, not a callable
  // conversion. Owner: tools.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return loaded_library_path(reinterpret_cast<const void *>(symbol));
}
[[nodiscard]] std::string sha256_bytes(std::span<const std::byte> bytes);
[[nodiscard]] std::string sha256_text(std::string_view text);
[[nodiscard]] std::string sha256_file(const std::filesystem::path &path);
[[nodiscard]] std::string round_trip_floating_text(double value);
[[nodiscard]] std::string json_string(std::string_view value);
[[nodiscard]] std::uint64_t
checked_product(const std::vector<std::uint64_t> &factors);
[[nodiscard]] std::uint64_t
sgemm_operations_per_iteration(const MatrixDimensions &dimensions);
[[nodiscard]] RawSampleSeries
derive_sample_series(std::uint32_t warmup, std::uint32_t iterations,
                     std::uint64_t work, std::vector<std::uint64_t> durations);

struct EvidenceRootRequest final {
  std::filesystem::path repository_root;
  std::filesystem::path evidence_root;
  std::string_view label;
  bool require_absolute = false;
};

[[nodiscard]] std::filesystem::path
resolve_evidence_root(const EvidenceRootRequest &request);

struct UnsignedOptionBounds final {
  std::uint64_t minimum;
  std::uint64_t maximum;
};

[[nodiscard]] std::uint64_t
parse_bounded_unsigned(std::string_view text, UnsignedOptionBounds bounds,
                       std::string_view error_message);

[[nodiscard]] std::string positive_floating_text(double value);

template <typename Value, typename ElementRenderer>
void render_json_array(std::ostringstream &output,
                       const std::vector<Value> &values,
                       const ElementRenderer &render_element) {
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      output << ',';
    }
    render_element(values[index]);
  }
  output << ']';
}

inline void render_string_array(std::ostringstream &output,
                                const std::vector<std::string> &values) {
  render_json_array(output, values, [&](const std::string &value) {
    output << json_string(value);
  });
}

inline void
render_unsigned_64_string_array(std::ostringstream &output,
                                const std::vector<std::uint64_t> &values) {
  render_json_array(output, values, [&](std::uint64_t value) {
    output << json_string(std::to_string(value));
  });
}

inline void render_positive_floating_array(std::ostringstream &output,
                                           const std::vector<double> &values) {
  render_json_array(output, values, [&](const double value) {
    output << positive_floating_text(value);
  });
}

inline constexpr int probe_failure_exit_code = 1;
inline constexpr int command_line_error_exit_code = 2;
inline constexpr int capability_refusal_exit_code = 5;

template <typename RunBody>
[[nodiscard]] int run_probe_main(std::string_view failure_prefix,
                                 RunBody &&body) {
  try {
    return std::forward<RunBody>(body)();
  } catch (const CapabilityRefusal &refusal) {
    std::cerr << "capability_refused:" << refusal.reason() << ':'
              << refusal.what() << '\n';
    return capability_refusal_exit_code;
  } catch (const CommandLineError &error) {
    std::cerr << "invalid_arguments: " << error.what() << '\n';
    return command_line_error_exit_code;
  } catch (const std::exception &caught_error) {
    std::cerr << failure_prefix << ": " << caught_error.what() << '\n';
    return probe_failure_exit_code;
  }
}
} // namespace kamerton::hardware_limits
