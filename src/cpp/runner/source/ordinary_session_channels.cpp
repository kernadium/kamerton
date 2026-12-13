#include "kamerton/runner/ordinary_session.hpp"

#include <cerrno>
#include <csignal>
#include <cstdio>

#include <fcntl.h>
#include <unistd.h>

namespace kamerton::runner::ordinary_session {
namespace {
[[nodiscard]] int capture(int descriptor) {
  // Fixed native command with one integer argument; no format string exists.
  // Owner: CPP shared runner.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
  const int duplicate = ::fcntl(descriptor, F_DUPFD_CLOEXEC, 3);
  if (duplicate < 0) {
    throw SessionError(4U, "could not duplicate session protocol descriptor");
  }
  return duplicate;
}
} // namespace

ProcessSessionChannel::ProcessSessionChannel() : input_(capture(STDIN_FILENO)) {
  try {
    output_ = capture(STDOUT_FILENO);
    if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
      throw SessionError(4U, "could not redirect native session stdout");
    }
    // Session mode owns this process's protocol channels. A controller that
    // closes its read end must produce an I/O failure, not kill the engine
    // before it can preserve an already-committed FINISH report.
    if (std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
      throw SessionError(4U, "could not install session pipe failure handling");
    }
    // If native initialization buffered diagnostic output, flush only after
    // redirecting fd1 so those bytes cannot enter the framed response stream.
    if (std::fflush(stdout) != 0) {
      throw SessionError(4U, "could not flush redirected native stdout");
    }
  } catch (...) {
    static_cast<void>(::close(input_));
    if (output_ >= 0) {
      static_cast<void>(::close(output_));
    }
    throw;
  }
}

ProcessSessionChannel::~ProcessSessionChannel() {
  static_cast<void>(::close(input_));
  static_cast<void>(::close(output_));
}

std::size_t ProcessSessionChannel::read(std::span<std::byte> destination) {
  for (;;) {
    const auto count = ::read(input_, destination.data(), destination.size());
    if (count >= 0) {
      return static_cast<std::size_t>(count);
    }
    if (errno != EINTR) {
      throw SessionError(4U, "could not read session protocol descriptor");
    }
  }
}

void ProcessSessionChannel::write(std::span<const std::byte> bytes) {
  while (!bytes.empty()) {
    const auto count = ::write(output_, bytes.data(), bytes.size());
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      throw SessionError(4U, "could not write complete session response");
    }
    bytes = bytes.subspan(static_cast<std::size_t>(count));
  }
}

} // namespace kamerton::runner::ordinary_session
