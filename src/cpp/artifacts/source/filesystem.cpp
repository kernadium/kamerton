#include "kamerton/artifacts/filesystem.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <memory>
#include <ostream>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

#include <ext/stdio_filebuf.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::artifacts {
namespace {

[[noreturn]] void io_failure(std::string_view message) {
  throw ArtifactError(ArtifactErrorCode::output_commit_failed, message);
}

class Descriptor final {
public:
  explicit Descriptor(int value) : value_(value) {
    if (value_ < 0) {
      io_failure("cannot open the declared output directory without following "
                 "symlinks");
    }
  }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  Descriptor(Descriptor &&other) noexcept
      : value_(std::exchange(other.value_, -1)) {}
  Descriptor &operator=(Descriptor &&) = delete;
  ~Descriptor() {
    if (value_ >= 0) {
      static_cast<void>(::close(value_));
    }
  }
  [[nodiscard]] int get() const noexcept { return value_; }
  [[nodiscard]] int release() noexcept { return std::exchange(value_, -1); }

private:
  int value_;
};

[[nodiscard]] Descriptor open_child(int parent,
                                    const std::filesystem::path &name) {
  // POSIX directory open requires no mode argument for these non-creating
  // flags. Owner: CPP shared.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  int descriptor = ::openat(parent, name.c_str(),
                            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (descriptor < 0 && errno == ENOENT) {
    if (::mkdirat(parent, name.c_str(), 0700) != 0 && errno != EEXIST) {
      io_failure("cannot create the declared output directory");
    }
    // Same fixed non-creating directory flags after mkdirat; no variadic
    // payload. Owner: CPP shared.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    descriptor = ::openat(parent, name.c_str(),
                          O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  }
  return Descriptor(descriptor);
}

[[nodiscard]] Descriptor directory(const std::filesystem::path &absolute) {
  if (!absolute.is_absolute() || absolute != absolute.lexically_normal()) {
    io_failure("output directory must be absolute and normalized");
  }
  auto current = std::make_unique<Descriptor>(
      // POSIX root directory open is non-creating and has no variadic payload.
      // Owner: CPP shared.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
      ::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  for (const auto &part : absolute.relative_path()) {
    if (part.empty() || part == "." || part == "..") {
      io_failure("invalid output directory component");
    }
    current = std::make_unique<Descriptor>(open_child(current->get(), part));
  }
  return std::move(*current);
}

struct FileIdentity final {
  dev_t device;
  ino_t inode;
  friend bool operator==(const FileIdentity &, const FileIdentity &) = default;
};

[[nodiscard]] FileIdentity identity(int descriptor) {
  struct stat observed{};
  if (::fstat(descriptor, &observed) != 0) {
    io_failure("cannot authenticate output handle");
  }
  return {.device = observed.st_dev, .inode = observed.st_ino};
}

[[nodiscard]] bool same_file(int parent, const std::string &name,
                             FileIdentity expected) noexcept {
  struct stat observed{};
  return ::fstatat(parent, name.c_str(), &observed, AT_SYMLINK_NOFOLLOW) == 0 &&
         observed.st_dev == expected.device &&
         observed.st_ino == expected.inode;
}

struct StagedArtifact final {
  Descriptor parent;
  std::string temporary_name;
  std::string final_name;
  FileIdentity file_identity;
  bool published = false;
};

void remove_owned(const StagedArtifact &artifact,
                  const std::string &name) noexcept {
  if (same_file(artifact.parent.get(), name, artifact.file_identity)) {
    static_cast<void>(::unlinkat(artifact.parent.get(), name.c_str(), 0));
  }
}

// NOLINTNEXTLINE(readability-function-size) source-exception: rules=SOURCE_COMPLEXITY; reason=One anchored file transaction keeps descriptor transfer synchronization byte authentication and exception cleanup together; owner=CPP
[[nodiscard]] StagedArtifact stage(const ArtifactWrite &write) {
  Descriptor parent = directory(write.destination().parent_path());
  static std::atomic<std::uint64_t> next_temporary{0U};
  std::string final_name = write.destination().filename().string();
  std::string temporary;
  int descriptor = -1;
  for (unsigned int attempt = 0U; attempt < 1024U; ++attempt) {
    temporary =
        ".kamerton-stage-" + std::to_string(::getpid()) + "-" +
        std::to_string(next_temporary.fetch_add(1U, std::memory_order_relaxed));
    descriptor =
        // POSIX create-once open supplies the required mode_t-compatible 0600.
        // Owner: CPP shared.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
        ::openat(parent.get(), temporary.c_str(),
                 O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (descriptor >= 0 || errno != EEXIST) {
      break;
    }
  }
  if (descriptor < 0) {
    io_failure("cannot create a private output staging file");
  }
  Descriptor descriptor_owner(descriptor);
  const FileIdentity file_identity = identity(descriptor_owner.get());
  StagedArtifact staged{
      .parent = std::move(parent),
      .temporary_name = std::move(temporary),
      .final_name = std::move(final_name),
      .file_identity = file_identity,
  };
  using CloseFile = int (*)(std::FILE *);
  std::unique_ptr<std::FILE, CloseFile> file(
      ::fdopen(descriptor_owner.get(), "wb"), &std::fclose);
  if (!file) {
    remove_owned(staged, staged.temporary_name);
    io_failure("cannot own the staging output stream");
  }
  static_cast<void>(descriptor_owner.release());
  try {
    const auto bytes = write.bytes();
    {
      // This installed libstdc++ adapter borrows the already-owned FILE handle;
      // it never reopens a pathname or transfers its anchored identity.
      __gnu_cxx::stdio_filebuf<char> buffer(file.get(), std::ios::out);
      std::ostream stream(&buffer);
      std::array<char, 4096U> block{};
      std::size_t offset = 0U;
      while (offset < bytes.size()) {
        const auto count = std::min(block.size(), bytes.size() - offset);
        for (std::size_t index = 0U; index < count; ++index) {
          block[index] = std::to_integer<char>(bytes[offset + index]);
        }
        stream.write(block.data(), static_cast<std::streamsize>(count));
        if (!stream) {
          io_failure("cannot write the complete output payload");
        }
        offset += count;
      }
      stream.flush();
      if (!stream) {
        io_failure("cannot flush the complete output payload");
      }
    }
    if (std::fflush(file.get()) != 0 || ::fsync(::fileno(file.get())) != 0) {
      io_failure("cannot write and synchronize the complete output payload");
    }
    if (std::fclose(file.release()) != 0) {
      io_failure("cannot close the synchronized output payload");
    }
    const auto check = read_bounded_file(write.destination().parent_path() /
                                             staged.temporary_name,
                                         bytes.size());
    if (check.size() != bytes.size() ||
        cryptography::sha256_hex(check) != cryptography::sha256_hex(bytes) ||
        !same_file(staged.parent.get(), staged.temporary_name,
                   staged.file_identity)) {
      io_failure("staged output failed independent byte authentication");
    }
  } catch (...) {
    remove_owned(staged, staged.temporary_name);
    throw;
  }
  return staged;
}

void validate_writes(const std::filesystem::path &root,
                     std::span<const ArtifactWrite> writes) {
  if (writes.empty() || !writes.back().is_report()) {
    io_failure("publication requires a final report");
  }
  for (std::size_t index = 0U; index < writes.size(); ++index) {
    const auto relative = writes[index].destination().lexically_relative(root);
    if (relative.empty() || relative == "." || relative.is_absolute() ||
        *relative.begin() == ".." ||
        writes[index].destination() !=
            writes[index].destination().lexically_normal() ||
        (writes[index].is_report() && index + 1U != writes.size())) {
      io_failure("publication is not contained or report-last");
    }
  }
}

} // namespace

std::vector<std::byte> read_bounded_file(const std::filesystem::path &path,
                                         std::uint64_t maximum_bytes) {
  if (!std::filesystem::is_regular_file(path)) {
    io_failure("input artifact is not a regular file");
  }
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    io_failure("cannot open input artifact");
  }
  std::vector<std::byte> bytes;
  std::array<char, 4096U> block{};
  while (file) {
    file.read(block.data(), static_cast<std::streamsize>(block.size()));
    const auto count = file.gcount();
    if (count < 0 ||
        static_cast<std::uint64_t>(count) > maximum_bytes - bytes.size()) {
      io_failure("input artifact exceeds its authenticated resource bound");
    }
    const auto available =
        std::span(block).first(static_cast<std::size_t>(count));
    const auto payload = std::as_bytes(available);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
  }
  if (!file.eof()) {
    io_failure("input artifact read failed");
  }
  return bytes;
}

bool FilesystemArtifactWriter::exists(
    const std::filesystem::path &destination) const {
  return std::filesystem::symlink_status(destination).type() !=
         std::filesystem::file_type::not_found;
}

std::vector<ArtifactWriteReceipt> FilesystemArtifactWriter::publish_create_once(
    const std::filesystem::path &output_directory,
    std::span<const ArtifactWrite> writes) {
  validate_writes(output_directory, writes);
  const Descriptor root = directory(output_directory);
  const FileIdentity root_identity = identity(root.get());
  std::vector<StagedArtifact> staged;
  std::vector<ArtifactWriteReceipt> receipts;
  staged.reserve(writes.size());
  receipts.reserve(writes.size());
  try {
    for (const auto &write : writes) {
      staged.push_back(stage(write));
    }
    for (std::size_t index = 0U; index < staged.size(); ++index) {
      const auto &artifact = staged[index];
      const Descriptor rechecked_root = directory(output_directory);
      const Descriptor rechecked_parent =
          directory(writes[index].destination().parent_path());
      if (identity(rechecked_root.get()) != root_identity ||
          identity(rechecked_parent.get()) != identity(artifact.parent.get()) ||
          !same_file(artifact.parent.get(), artifact.temporary_name,
                     artifact.file_identity)) {
        io_failure("publication directory or staging ownership changed");
      }
      if (::linkat(artifact.parent.get(), artifact.temporary_name.c_str(),
                   artifact.parent.get(), artifact.final_name.c_str(),
                   0) != 0) {
        io_failure("create-once output commit failed");
      }
      staged[index].published = true;
      if (!same_file(artifact.parent.get(), artifact.final_name,
                     artifact.file_identity) ||
          ::fsync(artifact.parent.get()) != 0) {
        io_failure(
            "committed output identity or directory synchronization failed");
      }
      receipts.emplace_back(writes[index].destination(),
                            writes[index].bytes().size(),
                            cryptography::sha256_hex(writes[index].bytes()));
    }
  } catch (...) {
    for (const auto &entry : std::views::reverse(staged)) {
      if (entry.published) {
        remove_owned(entry, entry.final_name);
      }
      remove_owned(entry, entry.temporary_name);
      static_cast<void>(::fsync(entry.parent.get()));
    }
    throw;
  }
  for (const auto &artifact : staged) {
    remove_owned(artifact, artifact.temporary_name);
  }
  return receipts;
}

contracts::protocol::detail::JsonValue
verified_build_artifact_json(const std::filesystem::path &path,
                             std::string_view expected_sha256,
                             std::uint64_t maximum_bytes) {
  if (cryptography::sha256_hex(read_bounded_file(path, maximum_bytes)) !=
      expected_sha256) {
    throw std::runtime_error(
        "native compiler input receipt differs from the compiled build");
  }
  contracts::protocol::detail::JsonObject result;
  result.names = {"path", "sha256"};
  result.values.push_back({.storage = path.string()});
  result.values.push_back({.storage = std::string(expected_sha256)});
  return {.storage = std::move(result)};
}

contracts::protocol::detail::JsonValue
native_producer_build_artifacts_json(const std::filesystem::path &receipt_path,
                                     std::string_view receipt_sha256,
                                     std::uint64_t maximum_bytes) {
  const auto executable = std::filesystem::read_symlink("/proc/self/exe");
  const auto executed_sha256 = cryptography::sha256_hex(
      read_bounded_file("/proc/self/exe", maximum_bytes));
  // The shared native artifact owner preserves the existing running-inode
  // rehash and the closed path ordering; neither engine supplies observed
  // bytes.
  std::array identities{
      std::pair{receipt_path.string(), std::string(receipt_sha256)},
      std::pair{executable.string(), executed_sha256},
  };
  std::ranges::sort(identities, {}, &decltype(identities)::value_type::first);
  contracts::protocol::detail::JsonValue::Array files;
  for (const auto &[path, digest] : identities) {
    files.push_back(verified_build_artifact_json(path, digest, maximum_bytes));
  }
  contracts::protocol::detail::JsonObject result;
  result.names = {"files", "absence_reason"};
  result.values.push_back({.storage = std::move(files)});
  result.values.push_back({.storage = nullptr});
  return {.storage = std::move(result)};
}

} // namespace kamerton::artifacts
