#include "common.hpp"
#include "publication.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <kamerton/cryptography/sha256.hpp>
#include <limits>
#include <numeric>
#include <sstream>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace kamerton::hardware_limits {
namespace {
class FileDescriptor final {
public:
  FileDescriptor(const std::filesystem::path &path, const bool follow)
      // Fixed read-only, non-creating flags; follow is only for /proc/self/exe.
      // This POSIX open has no mode payload. Owner: tools.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
      : descriptor_(::open(path.c_str(),
                           O_RDONLY | O_CLOEXEC | (follow ? 0 : O_NOFOLLOW))) {
    if (descriptor_ < 0) {
      const std::error_code error(errno, std::generic_category());
      throw ProbeError("cannot open diagnostic evidence: " + path.string() +
                       ": " + error.message());
    }
  }

  ~FileDescriptor() { static_cast<void>(::close(descriptor_)); }

  FileDescriptor(const FileDescriptor &) = delete;
  FileDescriptor &operator=(const FileDescriptor &) = delete;
  FileDescriptor(FileDescriptor &&) = delete;
  FileDescriptor &operator=(FileDescriptor &&) = delete;

  [[nodiscard]] int get() const noexcept { return descriptor_; }

private:
  int descriptor_;
};

[[nodiscard]] bool same_identity(const struct stat &left,
                                 const struct stat &right) {
  return left.st_dev == right.st_dev && left.st_ino == right.st_ino;
}

[[nodiscard]] std::string read_descriptor_bytes(const int descriptor,
                                                const struct stat &identity) {
  if (identity.st_size <= 0 ||
      static_cast<std::uintmax_t>(identity.st_size) >
          static_cast<std::uintmax_t>(
              std::numeric_limits<std::size_t>::max())) {
    throw ProbeError("diagnostic evidence has an unsupported byte count");
  }
  std::string contents(static_cast<std::size_t>(identity.st_size), '\0');
  std::size_t offset = 0;
  while (offset < contents.size()) {
    const std::size_t requested =
        std::min(contents.size() - offset,
                 static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
    const ssize_t read_count = ::pread(descriptor, contents.data() + offset,
                                       requested, static_cast<off_t>(offset));
    if (read_count < 0 && errno == EINTR) {
      continue;
    }
    if (read_count <= 0) {
      throw ProbeError("cannot read complete diagnostic evidence");
    }
    offset += static_cast<std::size_t>(read_count);
  }
  return contents;
}

} // namespace
[[nodiscard]] bool
is_repository_confined(const std::filesystem::path &relative) {
  if (relative.empty() || relative.is_absolute()) {
    return false;
  }
  return std::ranges::none_of(relative,
                              [](const std::filesystem::path &component) {
                                return component == ".." || component == ".";
                              });
}

bool disjoint_cache_floor_satisfied(const std::uint64_t buffer_bytes,
                                    const std::uint64_t cache_bytes) {
  // contract: inherited CPU roof's four-cache disjoint-working-set admission.
  // Two buffers >= four queried caches iff one buffer >= two caches. Guarding
  // the multiplication preserves that exact floor across uint64 extents.
  return cache_bytes > 0 &&
         cache_bytes <= std::numeric_limits<std::uint64_t>::max() / 2 &&
         buffer_bytes >= cache_bytes * 2;
}

bool valid_session_id(const std::string_view value) {
  // contract: portable standalone report/session grammar; changing 128 would
  // change both CLI admission and the closed report-schema limit.
  const auto alphanumeric = [](const char character) {
    return (character >= 'a' && character <= 'z') ||
           (character >= 'A' && character <= 'Z') ||
           (character >= '0' && character <= '9');
  };
  return !value.empty() && value.size() <= 128 && alphanumeric(value.front()) &&
         std::ranges::all_of(value, [&](const char character) {
           return alphanumeric(character) || character == '.' ||
                  character == '_' || character == '-';
         });
}
std::string sha256_bytes(const std::span<const std::byte> bytes) {
  return kamerton::cryptography::sha256_hex(bytes);
}

std::string sha256_text(const std::string_view text) {
  return sha256_bytes(std::as_bytes(std::span(text.data(), text.size())));
}

std::string sha256_file(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw ProbeError("cannot open authenticated file: " + path.string());
  }
  kamerton::cryptography::Sha256 digest;
  std::array<char, 65536> buffer{};
  while (input) {
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    digest.update(std::as_bytes(
        std::span(buffer.data(), static_cast<std::size_t>(input.gcount()))));
  }
  if (!input.eof()) {
    throw ProbeError("cannot read complete authenticated file: " +
                     path.string());
  }
  return digest.finalize_hex();
}

[[nodiscard]] AuthenticatedFile
authenticate_file(const std::filesystem::path &source,
                  const bool allow_proc_symlink) {
  const std::filesystem::path requested =
      std::filesystem::absolute(source).lexically_normal();
  if (allow_proc_symlink &&
      requested != std::filesystem::path("/proc/self/exe")) {
    throw ProbeError("only /proc/self/exe may follow a final evidence symlink");
  }
  const FileDescriptor descriptor(source, allow_proc_symlink);
  const std::filesystem::path canonical = std::filesystem::canonical(source);
  if (!allow_proc_symlink && canonical != requested) {
    throw ProbeError("diagnostic evidence path must not be a symbolic link");
  }
  struct stat initial{};
  struct stat visible{};
  if (::fstat(descriptor.get(), &initial) != 0 || !S_ISREG(initial.st_mode) ||
      ::stat(canonical.c_str(), &visible) != 0 ||
      !same_identity(initial, visible)) {
    throw ProbeError(
        "diagnostic evidence identity is not a visible regular file");
  }
  std::string contents = read_descriptor_bytes(descriptor.get(), initial);
  struct stat after_read{};
  if (::fstat(descriptor.get(), &after_read) != 0 ||
      !same_identity(initial, after_read) ||
      after_read.st_size != initial.st_size ||
      ::stat(canonical.c_str(), &visible) != 0 ||
      !same_identity(after_read, visible)) {
    throw ProbeError("diagnostic evidence changed while it was read");
  }
  const std::string digest = sha256_text(contents);
  return AuthenticatedFile{
      .canonical_path = canonical,
      .contents = std::move(contents),
      .sha256 = digest,
      .byte_count = static_cast<std::uint64_t>(initial.st_size),
  };
}

void require_matching_file(const AuthenticatedFile &observed,
                           const std::string_view digest,
                           const std::uint64_t byte_count) {
  if (observed.sha256 != digest || observed.byte_count != byte_count) {
    throw ProbeError(
        "authenticated evidence bytes changed after identity capture");
  }
}
namespace {
bool authenticate_incumbent(const std::filesystem::path &destination,
                            const std::string_view digest,
                            const std::uint64_t byte_count) {
  struct stat incumbent{};
  if (::lstat(destination.c_str(), &incumbent) == 0) {
    require_matching_file(authenticate_file(destination), digest, byte_count);
    return true;
  }
  if (errno != ENOENT) {
    throw ProbeError("cannot inspect evidence destination: " +
                     destination.string());
  }
  return false;
}
} // namespace
void retain_authenticated_file(const std::filesystem::path &destination,
                               const AuthenticatedFile &source) {
  if (authenticate_incumbent(destination, source.sha256, source.byte_count)) {
    return;
  }
  // Preserve original publication errors; never hide a durability failure with
  // a second canonical() call. Concurrent create remains a truthful refusal.
  publish_new_file_atomically(destination, source.contents);
  require_matching_file(authenticate_file(destination), source.sha256,
                        source.byte_count);
}
void retain_bound_file(const std::filesystem::path &destination,
                       const std::string_view digest,
                       const std::uint64_t byte_count,
                       const std::filesystem::path &source) {
  // A retained object authenticates independently of its mutable origin.
  // Only a missing object requires reading the origin again.
  if (authenticate_incumbent(destination, digest, byte_count)) {
    return;
  }
  const auto observed = authenticate_file(source);
  require_matching_file(observed, digest, byte_count);
  retain_authenticated_file(destination, observed);
}
std::filesystem::path loaded_library_path(const void *address) {
  Dl_info information{};
  if (::dladdr(address, &information) == 0 ||
      information.dli_fname == nullptr) {
    throw ProbeError("cannot identify actual loaded runtime library");
  }
  return std::filesystem::canonical(information.dli_fname);
}
std::string round_trip_floating_text(const double value) {
  if (!std::isfinite(value)) {
    throw ProbeError("binding floating-point value must be finite");
  }
  // derived: max_digits10 is reversible binary64 text, not a tolerance.
  std::ostringstream output;
  output << std::setprecision(std::numeric_limits<double>::max_digits10)
         << value;
  return output.str();
}

std::string json_string(const std::string_view value) {
  std::ostringstream output;
  output << '"';
  for (const char raw_character : value) {
    const unsigned char character = static_cast<unsigned char>(raw_character);
    switch (character) {
    case '"':
      output << "\\\"";
      break;
    case '\\':
      output << "\\\\";
      break;
    case '\b':
      output << "\\b";
      break;
    case '\f':
      output << "\\f";
      break;
    case '\n':
      output << "\\n";
      break;
    case '\r':
      output << "\\r";
      break;
    case '\t':
      output << "\\t";
      break;
    default:
      if (character < 0x20U) {
        output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
               << static_cast<unsigned int>(character) << std::dec;
      } else {
        output << character;
      }
      break;
    }
  }
  output << '"';
  return output.str();
}

namespace {

[[nodiscard]] double median(std::vector<double> values) {
  if (values.empty()) {
    throw ProbeError(
        "cannot derive a diagnostic roof from an empty sample vector");
  }
  std::ranges::sort(values);
  const std::size_t upper = values.size() / 2;
  if (values.size() % 2 == 1) {
    return values[upper];
  }
  return std::midpoint(values[upper - 1], values[upper]);
}

} // namespace

std::uint64_t checked_product(const std::vector<std::uint64_t> &factors) {
  std::uint64_t product = 1;
  for (const std::uint64_t factor : factors) {
    if (factor == 0) {
      throw ProbeError("exact diagnostic-roof work factors must be positive");
    }
    if (product > std::numeric_limits<std::uint64_t>::max() / factor) {
      throw ProbeError(
          "exact diagnostic-roof work count overflows unsigned 64-bit range");
    }
    product *= factor;
  }
  return product;
}

std::uint64_t
sgemm_operations_per_iteration(const MatrixDimensions &dimensions) {
  return checked_product(
      {2, dimensions.rows, dimensions.columns, dimensions.contraction});
}

RawSampleSeries
derive_sample_series(const std::uint32_t warmup_iterations,
                     const std::uint32_t iterations_per_sample,
                     const std::uint64_t work_per_iteration,
                     std::vector<std::uint64_t> durations_nanoseconds) {
  if (warmup_iterations == 0 || iterations_per_sample == 0) {
    throw ProbeError("diagnostic-roof warmup and measured iteration counts "
                     "must be positive");
  }
  if (durations_nanoseconds.size() < minimum_sample_count ||
      durations_nanoseconds.size() > maximum_sample_count) {
    throw ProbeError(
        "diagnostic roof requires between eight and sixty-four raw samples");
  }
  const std::uint64_t work_per_sample =
      checked_product({work_per_iteration, iterations_per_sample});
  std::vector<double> rates;
  rates.reserve(durations_nanoseconds.size());
  for (const std::uint64_t duration : durations_nanoseconds) {
    if (duration == 0) {
      throw ProbeError(
          "synchronized diagnostic-roof duration must be positive");
    }
    const double rate = static_cast<double>(work_per_sample) * 1'000'000'000.0 /
                        static_cast<double>(duration);
    if (!std::isfinite(rate) || rate <= 0.0) {
      throw ProbeError(
          "derived diagnostic-roof rate must be finite and positive");
    }
    rates.push_back(rate);
  }
  const double sample_median = median(rates);
  return RawSampleSeries{
      .warmup_iterations = warmup_iterations,
      .iterations_per_sample = iterations_per_sample,
      .work_per_iteration = work_per_iteration,
      .durations_nanoseconds = std::move(durations_nanoseconds),
      .rates_per_second = std::move(rates),
      .median_per_second = sample_median,
  };
}

namespace {

struct DirectoryChain final {
  std::filesystem::path leaf;
  std::filesystem::path repository_root;
  std::string_view label;
};

void synchronize_directory_chain(const DirectoryChain &chain) {
  std::filesystem::path current = chain.leaf;
  while (true) {
    synchronize_directory(current);
    if (current == chain.repository_root) {
      return;
    }
    current = current.parent_path();
    if (current.empty() || (current != chain.repository_root &&
                            !is_repository_confined(std::filesystem::relative(
                                current, chain.repository_root)))) {
      throw ProbeError(std::string(chain.label) +
                       " evidence directory chain escaped the repository");
    }
  }
}

} // namespace

std::filesystem::path
resolve_evidence_root(const EvidenceRootRequest &request) {
  const std::filesystem::path repository_root =
      std::filesystem::canonical(request.repository_root);
  if (request.require_absolute && !request.evidence_root.is_absolute()) {
    throw ProbeError(std::string(request.label) +
                     " evidence root must be an absolute path");
  }
  const auto directory = inspect_publication_directory(request.evidence_root);
  if (!directory.is_directory) {
    throw ProbeError(std::string(request.label) +
                     " evidence root must be a pre-existing directory: " +
                     directory.requested.string());
  }
  std::error_code canonical_error;
  const std::filesystem::path evidence_root =
      std::filesystem::canonical(request.evidence_root, canonical_error);
  if (canonical_error || evidence_root != directory.requested) {
    throw ProbeError(std::string(request.label) +
                     " evidence root must not traverse symbolic links");
  }
  if (!is_repository_confined(
          evidence_root.lexically_relative(repository_root))) {
    throw ProbeError(std::string(request.label) +
                     " evidence root must be repository-confined");
  }
  synchronize_directory_chain({
      .leaf = evidence_root,
      .repository_root = repository_root,
      .label = request.label,
  });
  return evidence_root;
}

std::uint64_t parse_bounded_unsigned(const std::string_view text,
                                     const UnsignedOptionBounds bounds,
                                     const std::string_view error_message) {
  std::uint64_t value = 0;
  const char *const begin = text.data();
  const char *const end = begin + text.size();
  const auto [position, error] = std::from_chars(begin, end, value);
  if (error != std::errc{} || position != end || value < bounds.minimum ||
      value > bounds.maximum) {
    throw CommandLineError(std::string(error_message));
  }
  return value;
}

std::string positive_floating_text(const double value) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw ProbeError(
        "probe report cannot serialize a non-positive or non-finite rate");
  }
  return round_trip_floating_text(value);
}

} // namespace kamerton::hardware_limits
