#include "publication.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace kamerton::hardware_limits {

PublicationDirectory
inspect_publication_directory(const std::filesystem::path &path) {
  const std::filesystem::path requested =
      std::filesystem::absolute(path).lexically_normal();
  std::error_code error;
  const std::filesystem::file_status status =
      std::filesystem::symlink_status(requested, error);
  return {
      .requested = requested,
      .is_directory = !error && std::filesystem::is_directory(status),
  };
}

namespace {

[[nodiscard]] PublicationError file_error(const std::string_view operation,
                                          const std::filesystem::path &path,
                                          const int error_number) {
  const std::error_code error(error_number, std::generic_category());
  return PublicationError(std::string(operation) + " " + path.string() + ": " +
                          error.message());
}

[[nodiscard]] bool same_identity(const struct stat &left,
                                 const struct stat &right) {
  return left.st_dev == right.st_dev && left.st_ino == right.st_ino;
}

[[nodiscard]] std::string error_description(const int error_number) {
  return std::error_code(error_number, std::generic_category()).message();
}

enum class LinkMethod : std::uint8_t { automatic, proc_descriptor };

void observe(const PublicationObserver &observer, const PublicationStage stage,
             const std::filesystem::path &destination) {
  if (static_cast<bool>(observer)) {
    observer(stage, destination);
  }
}

[[nodiscard]] int
open_directory_without_symlinks(const std::filesystem::path &path) {
  const std::filesystem::path absolute_path =
      std::filesystem::absolute(path).lexically_normal();
  // POSIX root directory open has fixed non-creating flags and no mode payload.
  // Owner: tools.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  int descriptor = ::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (descriptor < 0) {
    throw file_error("cannot open filesystem root for roof-report parent",
                     absolute_path, errno);
  }
  try {
    for (const std::filesystem::path &component :
         absolute_path.relative_path()) {
      if (component.empty() || component == ".") {
        continue;
      }
      const int next_descriptor =
          // POSIX traversal opens only a directory with fixed non-creating
          // flags, without a mode payload. Owner: tools.
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
          ::openat(descriptor, component.c_str(),
                   O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
      if (next_descriptor < 0) {
        throw file_error("cannot open symlink-free roof-report parent",
                         absolute_path, errno);
      }
      const int previous_descriptor =
          std::exchange(descriptor, next_descriptor);
      static_cast<void>(::close(previous_descriptor));
    }
  } catch (...) {
    static_cast<void>(::close(descriptor));
    throw;
  }
  return descriptor;
}

class DirectoryDescriptor final {
public:
  explicit DirectoryDescriptor(const std::filesystem::path &path)
      : path_(std::filesystem::absolute(path).lexically_normal()),
        descriptor_(open_directory_without_symlinks(path_)) {
    if (::fstat(descriptor_, &identity_) != 0 || !S_ISDIR(identity_.st_mode)) {
      const int identity_error = errno;
      static_cast<void>(::close(descriptor_));
      descriptor_ = -1;
      throw file_error("cannot authenticate roof-report parent directory",
                       path_, identity_error);
    }
    verify_visible();
  }

  ~DirectoryDescriptor() {
    if (descriptor_ >= 0) {
      static_cast<void>(::close(descriptor_));
    }
  }

  DirectoryDescriptor(const DirectoryDescriptor &) = delete;
  DirectoryDescriptor &operator=(const DirectoryDescriptor &) = delete;
  DirectoryDescriptor(DirectoryDescriptor &&) = delete;
  DirectoryDescriptor &operator=(DirectoryDescriptor &&) = delete;

  [[nodiscard]] int get() const { return descriptor_; }

  void verify_visible() const {
    struct stat visible{};
    if (::lstat(path_.c_str(), &visible) != 0 || !S_ISDIR(visible.st_mode) ||
        !same_identity(identity_, visible)) {
      throw PublicationError("roof-report parent directory identity changed: " +
                             path_.string());
    }
  }

  void synchronize() const {
    while (::fsync(descriptor_) != 0) {
      if (errno != EINTR) {
        throw file_error("cannot synchronize roof-report parent directory",
                         path_, errno);
      }
    }
  }

  void synchronize_noexcept() const noexcept {
    while (::fsync(descriptor_) != 0 && errno == EINTR) {
    }
  }

private:
  std::filesystem::path path_;
  struct stat identity_{};
  int descriptor_ = -1;
};

class UnnamedTemporaryFile final {
public:
  UnnamedTemporaryFile(const DirectoryDescriptor &parent,
                       std::filesystem::path parent_path)
      : parent_(parent), parent_path_(std::move(parent_path)),
        // POSIX unnamed-inode creation uses fixed flags and the required
        // literal permission mode 0600, with no other payload. Owner: tools.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
        descriptor_(::openat(parent_.get(), ".", O_TMPFILE | O_RDWR | O_CLOEXEC,
                             0600)) {
    if (descriptor_ < 0) {
      throw file_error("cannot create unnamed roof-report temporary inode",
                       parent_path_, errno);
    }
    if (::fstat(descriptor_, &written_identity_) != 0 ||
        !S_ISREG(written_identity_.st_mode)) {
      const int identity_error = errno;
      static_cast<void>(::close(descriptor_));
      descriptor_ = -1;
      throw file_error("cannot authenticate unnamed roof-report inode",
                       parent_path_, identity_error);
    }
  }

  ~UnnamedTemporaryFile() {
    if (published_ && !committed_) {
      rollback_noexcept();
    }
    if (descriptor_ >= 0) {
      static_cast<void>(::close(descriptor_));
    }
  }

  UnnamedTemporaryFile(const UnnamedTemporaryFile &) = delete;
  UnnamedTemporaryFile &operator=(const UnnamedTemporaryFile &) = delete;
  UnnamedTemporaryFile(UnnamedTemporaryFile &&) = delete;
  UnnamedTemporaryFile &operator=(UnnamedTemporaryFile &&) = delete;

  void write_and_sync(const std::string_view contents,
                      const std::filesystem::path &destination,
                      const PublicationObserver &observer) const {
    std::size_t written = 0;
    while (written < contents.size()) {
      const std::size_t request = std::min(
          contents.size() - written,
          static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
      const ssize_t result =
          ::write(descriptor_, contents.data() + written, request);
      if (result < 0 && errno == EINTR) {
        continue;
      }
      if (result <= 0) {
        throw file_error("cannot write complete roof-report temporary inode",
                         parent_path_, errno);
      }
      written += static_cast<std::size_t>(result);
    }
    while (::fsync(descriptor_) != 0) {
      if (errno != EINTR) {
        throw file_error("cannot synchronize roof-report temporary inode",
                         parent_path_, errno);
      }
    }
    verify_contents(contents);
    observe(observer, PublicationStage::file_synchronized, destination);
  }

  void publish(const std::filesystem::path &destination,
               const PublicationObserver &observer, const LinkMethod method) {
    filename_ = destination.filename();
    if (filename_.empty() || filename_ == "." || filename_ == "..") {
      throw PublicationError(
          "roof-report destination must have a regular filename");
    }
    parent_.verify_visible();
    observe(observer, PublicationStage::before_link, destination);
    link_without_replacement(destination, method);
    published_ = true;
    verify_published(destination);
    observe(observer, PublicationStage::linked_before_directory_sync,
            destination);
    parent_.synchronize();
    parent_.verify_visible();
    verify_published(destination);
    // The authenticated link is durable now; later close/observer errors must
    // never roll it back. Earlier failures still remove only our own inode.
    committed_ = true;
    observe(observer, PublicationStage::directory_synchronized, destination);
    const int descriptor = std::exchange(descriptor_, -1);
    if (::close(descriptor) != 0) {
      throw file_error(
          "roof report is durable but its inode descriptor could not close",
          destination, errno);
    }
  }

private:
  void verify_contents(const std::string_view contents) const {
    struct stat identity{};
    if (::fstat(descriptor_, &identity) != 0 ||
        !same_identity(identity, written_identity_) || identity.st_size < 0 ||
        static_cast<std::uintmax_t>(identity.st_size) != contents.size()) {
      throw PublicationError(
          "roof-report temporary inode identity or size changed");
    }
    std::string observed(contents.size(), '\0');
    std::size_t offset = 0;
    while (offset < observed.size()) {
      const ssize_t result =
          ::pread(descriptor_, observed.data() + offset,
                  observed.size() - offset, static_cast<off_t>(offset));
      if (result < 0 && errno == EINTR) {
        continue;
      }
      if (result <= 0) {
        throw file_error("cannot reread roof-report temporary inode",
                         parent_path_, errno);
      }
      offset += static_cast<std::size_t>(result);
    }
    if (observed != contents) {
      throw PublicationError(
          "roof-report temporary inode bytes differ from requested contents");
    }
  }

  void link_without_replacement(const std::filesystem::path &destination,
                                const LinkMethod method) const {
    int direct_error = 0;
    if (method == LinkMethod::automatic) {
      if (::linkat(descriptor_, "", parent_.get(), filename_.c_str(),
                   AT_EMPTY_PATH) == 0) {
        return;
      }
      direct_error = errno;
      if (direct_error == EEXIST) {
        throw file_error("cannot create roof report without replacement",
                         destination, direct_error);
      }
    }
    const std::filesystem::path descriptor_path =
        std::filesystem::path("/proc/self/fd") / std::to_string(descriptor_);
    if (::linkat(AT_FDCWD, descriptor_path.c_str(), parent_.get(),
                 filename_.c_str(), AT_SYMLINK_FOLLOW) == 0) {
      return;
    }
    const int proc_error = errno;
    if (proc_error == EEXIST) {
      throw file_error("cannot create roof report without replacement",
                       destination, proc_error);
    }
    if (method == LinkMethod::proc_descriptor) {
      throw file_error(
          "cannot create roof report through /proc/self/fd without replacement",
          destination, proc_error);
    }
    throw PublicationError("cannot create roof report without replacement: "
                           "linkat(AT_EMPTY_PATH) failed with " +
                           error_description(direct_error) +
                           "; secure /proc/self/fd fallback failed with " +
                           error_description(proc_error) + ": " +
                           destination.string());
  }

  void verify_published(const std::filesystem::path &destination) const {
    struct stat published{};
    if (::fstatat(parent_.get(), filename_.c_str(), &published,
                  AT_SYMLINK_NOFOLLOW) != 0) {
      throw file_error("cannot authenticate published roof report", destination,
                       errno);
    }
    if (!S_ISREG(published.st_mode) ||
        !same_identity(written_identity_, published)) {
      throw PublicationError(
          "published roof report does not identify the written inode");
    }
  }

  void rollback_noexcept() const noexcept {
    struct stat published{};
    if (::fstatat(parent_.get(), filename_.c_str(), &published,
                  AT_SYMLINK_NOFOLLOW) != 0 ||
        !same_identity(written_identity_, published)) {
      return;
    }
    if (::unlinkat(parent_.get(), filename_.c_str(), 0) == 0) {
      parent_.synchronize_noexcept();
    }
  }

  const DirectoryDescriptor &parent_;
  std::filesystem::path parent_path_;
  std::filesystem::path filename_;
  struct stat written_identity_{};
  int descriptor_ = -1;
  bool published_ = false;
  bool committed_ = false;
};

void publish_with_method(const std::filesystem::path &destination,
                         const std::string_view contents,
                         const PublicationObserver &observer,
                         const LinkMethod method) {
  const std::filesystem::path parent = destination.has_parent_path()
                                           ? destination.parent_path()
                                           : std::filesystem::current_path();
  const DirectoryDescriptor parent_directory(parent);
  UnnamedTemporaryFile output(parent_directory, parent);
  output.write_and_sync(contents, destination, observer);
  output.publish(destination, observer, method);
}

} // namespace

void synchronize_directory(const std::filesystem::path &path) {
  const DirectoryDescriptor directory(path);
  directory.synchronize();
  directory.verify_visible();
}

void publish_new_file_atomically(const std::filesystem::path &destination,
                                 const std::string_view contents,
                                 const PublicationObserver &observer) {
  publish_with_method(destination, contents, observer, LinkMethod::automatic);
}

namespace testing {

void publish_new_file_with_proc_descriptor_link(
    const std::filesystem::path &destination, const std::string_view contents) {
  publish_with_method(destination, contents, nullptr,
                      LinkMethod::proc_descriptor);
}

} // namespace testing

} // namespace kamerton::hardware_limits
