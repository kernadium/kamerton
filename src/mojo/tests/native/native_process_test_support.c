/* Native test subprocess only: exact argv, no shell, bounded drain/reap, and
 * captured stdout byte count. */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct {
  const char *binary, *verb, *request, *report;
} TestProcessArguments;

typedef struct {
  const char *binary, *verb, *report, *working_directory, *source_binding_ref;
} TestSessionArguments;

typedef struct {
  int fd;
  short events;
  int64_t deadline_ms;
} BoundedPoll;

typedef struct {
  int fd;
  const uint8_t *bytes;
  size_t length;
  int64_t deadline_ms;
} BoundedWrite;

typedef struct {
  int fd;
  pid_t child;
  int64_t deadline_ms;
} BoundedPipeWait;

enum {
  kProcessTimeoutMs = 60000,
  kSessionTimeoutMs = 10000,
  kSessionArgCount = 5,
};

static int64_t monotonic_ms(void) {
  struct timespec now = {0, 0};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
    return -1;
  }
  return ((int64_t)now.tv_sec * 1000) + ((int64_t)now.tv_nsec / 1000000);
}

static int set_nonblocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return -1;
  }
  return fcntl(fd, F_SETFL,
               (int)((unsigned int)flags | (unsigned int)O_NONBLOCK));
}

static void kill_and_reap(pid_t child) {
  (void)kill(child, SIGKILL);
  int status = 0;
  while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
  }
}

static int wait_poll(const BoundedPoll *spec) {
  for (;;) {
    int64_t now = monotonic_ms();
    if (now < 0 || now >= spec->deadline_ms) {
      return -1;
    }
    struct pollfd pfd = {spec->fd, spec->events, 0};
    int ready = poll(&pfd, 1, (int)(spec->deadline_ms - now));
    if (ready < 0 && errno == EINTR) {
      continue;
    }
    return ready > 0 ? 0 : -1;
  }
}

static int write_bounded(const BoundedWrite *request) {
  size_t offset = 0;
  const BoundedPoll spec = {request->fd, POLLOUT, request->deadline_ms};
  while (offset < request->length) {
    if (wait_poll(&spec) != 0) {
      return -1;
    }
    ssize_t wrote =
        write(request->fd, request->bytes + offset, request->length - offset);
    if (wrote < 0 && (errno == EINTR || errno == EAGAIN)) {
      continue;
    }
    if (wrote <= 0) {
      return -1;
    }
    offset += (size_t)wrote;
  }
  return 0;
}

static int read_bounded_stdout(const BoundedPipeWait *wait,
                               uint64_t *count_out) {
  uint64_t count = 0;
  uint8_t bytes[4096];
  const BoundedPoll spec = {wait->fd, POLLIN, wait->deadline_ms};
  for (;;) {
    if (wait_poll(&spec) != 0) {
      return -1;
    }
    ssize_t read_count = read(wait->fd, bytes, sizeof(bytes));
    if (read_count < 0 && (errno == EINTR || errno == EAGAIN)) {
      continue;
    }
    if (read_count < 0 || count + (uint64_t)read_count > UINT32_MAX) {
      return -1;
    }
    if (read_count == 0) {
      *count_out = count;
      return 0;
    }
    count += (uint64_t)read_count;
  }
}

static uint64_t wait_bounded_child(const BoundedPipeWait *wait) {
  int status = 0;
  for (;;) {
    pid_t waited = waitpid(wait->child, &status, WNOHANG);
    if (waited == wait->child) {
      return WIFEXITED(status) ? ((uint64_t)WEXITSTATUS(status) << 32U)
                               : UINT64_MAX;
    }
    if (waited < 0 && errno != EINTR) {
      return UINT64_MAX;
    }
    int64_t now = monotonic_ms();
    if (now < 0 || now >= wait->deadline_ms) {
      kill_and_reap(wait->child);
      return UINT64_MAX;
    }
    const struct timespec pause = {0, 10000000L};
    (void)nanosleep(&pause, NULL);
  }
}

static uint64_t finish_bounded_pipe(const BoundedPipeWait *wait) {
  uint64_t count = 0;
  int read_ok = read_bounded_stdout(wait, &count);
  close(wait->fd);
  if (read_ok != 0) {
    kill_and_reap(wait->child);
    return UINT64_MAX;
  }
  uint64_t result = wait_bounded_child(wait);
  return result == UINT64_MAX ? UINT64_MAX : result | count;
}

static void execute_test_child(const TestProcessArguments *arguments,
                               const int output[2]) {
  close(output[0]);
  if (dup2(output[1], STDOUT_FILENO) < 0) {
    _exit(127);
  }
  close(output[1]);
  execl(arguments->binary, arguments->binary, arguments->verb, "--request",
        arguments->request, "--report", arguments->report, (char *)0);
  _exit(127);
}

static void execute_session_child(const TestSessionArguments *arguments,
                                  const int input[2], const int output[2]) {
  close(input[1]);
  close(output[0]);
  if (dup2(input[0], STDIN_FILENO) < 0 || dup2(output[1], STDOUT_FILENO) < 0) {
    _exit(127);
  }
  close(input[0]);
  close(output[1]);
  if (chdir(arguments->working_directory) != 0) {
    _exit(126);
  }
  if (setenv("KAMERTON_SOURCE_BINDING_REFERENCE", arguments->source_binding_ref,
             1) != 0) {
    _exit(125);
  }
  execl(arguments->binary, arguments->binary, arguments->verb, "--session",
        "--report", arguments->report, (char *)0);
  _exit(127);
}

static int valid_session_args(const char *const args[kSessionArgCount]) {
  if (!args) {
    return 0;
  }
  for (int index = 0; index < kSessionArgCount; ++index) {
    if (!args[index]) {
      return 0;
    }
  }
  return 1;
}

static int open_session_pipes(int input[2], int output[2]) {
  if (pipe2(input, O_CLOEXEC) != 0) {
    return -1;
  }
  if (pipe2(output, O_CLOEXEC) != 0) {
    close(input[0]);
    close(input[1]);
    return -1;
  }
  return 0;
}

extern uint64_t kamerton_mojo_test_process(const char *binary, const char *verb,
                                           const char *request,
                                           const char *report) {
  int output[2] = {-1, -1};
  if (pipe2(output, O_CLOEXEC) != 0) {
    return UINT64_MAX;
  }
  pid_t child = fork();
  if (child < 0) {
    close(output[0]);
    close(output[1]);
    return UINT64_MAX;
  }
  if (child == 0) {
    const TestProcessArguments arguments = {binary, verb, request, report};
    execute_test_child(&arguments, output);
  }
  close(output[1]);
  int64_t start_ms = monotonic_ms();
  if (start_ms < 0 || set_nonblocking(output[0]) != 0) {
    close(output[0]);
    kill_and_reap(child);
    return UINT64_MAX;
  }
  const BoundedPipeWait wait = {
      output[0],
      child,
      start_ms + (int64_t)kProcessTimeoutMs,
  };
  return finish_bounded_pipe(&wait);
}

extern uint64_t
kamerton_mojo_test_session_process(const char *const args[kSessionArgCount],
                                   const uint8_t *stdin_bytes,
                                   size_t stdin_len) {
  int input[2] = {-1, -1};
  int output[2] = {-1, -1};
  if (!valid_session_args(args) || open_session_pipes(input, output) != 0) {
    return UINT64_MAX;
  }
  pid_t child = fork();
  if (child < 0) {
    close(input[0]);
    close(input[1]);
    close(output[0]);
    close(output[1]);
    return UINT64_MAX;
  }
  if (child == 0) {
    const TestSessionArguments arguments = {
        args[0], args[1], args[2], args[3], args[4],
    };
    execute_session_child(&arguments, input, output);
  }
  close(input[0]);
  close(output[1]);
  int64_t start_ms = monotonic_ms();
  if (start_ms < 0 || set_nonblocking(input[1]) != 0 ||
      set_nonblocking(output[0]) != 0) {
    close(input[1]);
    close(output[0]);
    kill_and_reap(child);
    return UINT64_MAX;
  }
  int64_t deadline_ms = start_ms + (int64_t)kSessionTimeoutMs;
  const BoundedWrite req = {input[1], stdin_bytes, stdin_len, deadline_ms};
  int wrote_ok = write_bounded(&req);
  close(input[1]);
  if (wrote_ok != 0) {
    close(output[0]);
    kill_and_reap(child);
    return UINT64_MAX;
  }
  const BoundedPipeWait wait = {output[0], child, deadline_ms};
  return finish_bounded_pipe(&wait);
}

extern uint64_t kamerton_mojo_test_wait_bounded_pipe(const int32_t pair[2]) {
  int32_t out_read_fd = pair[0];
  int32_t child_pid = pair[1];
  if (out_read_fd < 0 || child_pid <= 0) {
    return UINT64_MAX;
  }
  int64_t start_ms = monotonic_ms();
  if (start_ms < 0 || set_nonblocking(out_read_fd) != 0) {
    close(out_read_fd);
    kill_and_reap((pid_t)child_pid);
    return UINT64_MAX;
  }
  const BoundedPipeWait wait = {
      out_read_fd,
      (pid_t)child_pid,
      start_ms + (int64_t)kSessionTimeoutMs,
  };
  return finish_bounded_pipe(&wait);
}
