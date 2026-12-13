#include "kamerton/runner/ordinary_session.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"

namespace kamerton::runner::ordinary_session {
namespace {
namespace json = contracts::protocol::detail;

class Descriptor final {
public:
  explicit Descriptor(int value) : value_(require_open(value)) {}
  ~Descriptor() { static_cast<void>(::close(value_)); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  Descriptor(Descriptor &&) = delete;
  Descriptor &operator=(Descriptor &&) = delete;
  void reset(int next) {
    const int opened = require_open(next);
    static_cast<void>(::close(value_));
    value_ = opened;
  }
  [[nodiscard]] int get() const noexcept { return value_; }

private:
  [[nodiscard]] static int require_open(int value) {
    if (value < 0) {
      throw SessionError(4U,
                         "could not open session metadata without symlinks");
    }
    return value;
  }

  int value_;
};

[[nodiscard]] Descriptor metadata_file(const std::filesystem::path &path) {
  if (!path.is_absolute() || path != path.lexically_normal() ||
      path.filename().empty()) {
    throw SessionError(4U,
                       "session metadata path must be absolute and normalized");
  }
  Descriptor directory(
      // Fixed noncreating flags, with no variadic mode argument. Owner: CPP
      // runner.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
      ::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  for (const auto &part : path.parent_path().relative_path()) {
    directory.reset(
        // Fixed noncreating flags, with no variadic mode argument. Owner: CPP
        // runner.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
        ::openat(directory.get(), part.c_str(),
                 O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  }
  // O_NONBLOCK prevents a substituted FIFO from blocking before fstat rejects
  // it. Fixed noncreating flags; no mode argument. Owner: CPP runner.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  return Descriptor(::openat(directory.get(), path.filename().c_str(),
                             O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
}

[[nodiscard]] std::vector<std::byte>
metadata_bytes(const std::filesystem::path &path) {
  const auto descriptor = metadata_file(path);
  struct stat observed{};
  if (::fstat(descriptor.get(), &observed) != 0 || !S_ISREG(observed.st_mode) ||
      observed.st_size <= 0 ||
      std::cmp_greater(observed.st_size, maximum_frame_bytes)) {
    throw SessionError(4U, "session metadata is not a bounded regular file");
  }
  std::vector<std::byte> result(static_cast<std::size_t>(observed.st_size));
  std::span pending(result);
  while (!pending.empty()) {
    const auto count = ::read(descriptor.get(), pending.data(), pending.size());
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      throw SessionError(
          4U, "session metadata ended before its regular file extent");
    }
    pending = pending.subspan(static_cast<std::size_t>(count));
  }
  std::byte trailing{};
  for (;;) {
    const auto count = ::read(descriptor.get(), &trailing, 1U);
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count != 0) {
      throw SessionError(4U, "session metadata grew during authentication");
    }
    return result;
  }
}

[[nodiscard]] bool is_git_identity(std::string_view identity) {
  return (identity.size() == 40U || identity.size() == 64U) &&
         identity.find_first_not_of('0') != std::string_view::npos &&
         std::ranges::all_of(identity, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

void match_source(const json::JsonObject &carrier,
                  const CompiledSource &source) {
  constexpr std::array<std::string_view, 7U> fields{
      "source_commit",      "source_tree",   "source_object_format",
      "source_input_paths", "spec_versions", "file_format_versions",
      "protocol_versions",
  };
  detail::exact_fields(carrier, fields);
  if (!source.committed || !is_git_identity(source.tree) ||
      !json::is_null(
          json::required(carrier, "source_commit", "source binding")) ||
      detail::text(carrier, "source_tree") != source.tree ||
      detail::text(carrier, "source_object_format") !=
          (source.tree.size() == 40U ? "sha1" : "sha256") ||
      !json::consumed_versions_match(carrier)) {
    throw SessionError(
        4U, "source carrier differs from native compiled source facts");
  }
  const auto &declared =
      json::required(carrier, "source_input_paths", "source binding");
  json::require_source_input_files(declared);
  const auto &paths = json::require_array(declared, "source input paths");
  if (paths.size() != source.roots.size()) {
    throw SessionError(
        4U, "source carrier read set differs from compiler discovery");
  }
  for (std::size_t index = 0U; index < paths.size(); ++index) {
    if (json::require_string(paths[index], "source path") !=
        source.roots[index]) {
      throw SessionError(
          4U, "source carrier read set order differs from compiled facts");
    }
  }
}
} // namespace

JsonValue
authenticate_source_binding(const std::filesystem::path &request_directory,
                            std::span<const std::byte> reference_bytes,
                            const CompiledSource &source) {
  try {
    if (reference_bytes.size() > maximum_frame_bytes) {
      throw SessionError(
          4U, "source artifact reference exceeds the metadata bound");
    }
    const auto reference_value = detail::canonical_object(reference_bytes);
    const auto &reference =
        json::require_object(reference_value, "source reference");
    constexpr std::array<std::string_view, 3U> fields{
        "path",
        "byte_count",
        "sha256",
    };
    detail::exact_fields(reference, fields);
    const auto count = detail::integer(reference, "byte_count");
    if (detail::text(reference, "path") != "source-binding.json" ||
        count == 0U || count > maximum_frame_bytes) {
      throw SessionError(4U,
                         "source artifact reference path or extent differs");
    }
    const artifacts::ArtifactPayload payload(
        contracts::protocol::ArtifactReference(
            "source_binding",
            std::string(contracts::protocol::engine_protocol_contract_id),
            "application/json", "source-binding.json", std::to_string(count),
            detail::text(reference, "sha256")),
        metadata_bytes(request_directory / "source-binding.json"));
    auto carrier = detail::canonical_object(payload.bytes());
    match_source(json::require_object(carrier, "source binding"), source);
    return carrier;
  } catch (const std::exception &error) {
    throw SessionError(4U, error.what());
  }
}

JsonValue
committed_report_reference(const std::filesystem::path &request_directory,
                           const std::filesystem::path &report_path) {
  try {
    const auto relative = report_path.lexically_relative(request_directory);
    if (!request_directory.is_absolute() || !report_path.is_absolute() ||
        relative.empty() || relative == "." ||
        !json::is_declared_path(relative.generic_string())) {
      throw SessionError(4U, "committed report is not request-contained");
    }
    auto retained = metadata_bytes(report_path);
    const auto report = detail::canonical_object(retained);
    if (detail::text(json::require_object(report, "report"), "status") !=
        "success") {
      throw SessionError(
          4U, "FINISH requires an actually committed successful report");
    }
    const artifacts::ArtifactPayload payload(
        contracts::protocol::OutputDeclaration(
            "report",
            std::string(contracts::protocol::engine_protocol_contract_id),
            "application/json", relative.generic_string()),
        std::move(retained));
    json::JsonObject reference;
    reference.names = {
        "name", "contract_id", "media_type", "path", "byte_count", "sha256",
    };
    for (const auto &value : std::array<std::string, 6U>{
             "report",
             std::string(contracts::protocol::engine_protocol_contract_id),
             "application/json",
             relative.generic_string(),
             payload.reference().byte_count(),
             payload.reference().sha256(),
         }) {
      reference.values.push_back({.storage = value});
    }
    return {.storage = std::move(reference)};
  } catch (const std::exception &error) {
    throw SessionError(4U, error.what(), true);
  }
}

} // namespace kamerton::runner::ordinary_session
