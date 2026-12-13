/* Native test subprocess only: exact argv, no shell, and captured stdout byte
 * count. */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
  const char *binary, *verb, *request, *report;
} TestProcessArguments;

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

static uint64_t capture_test_stdout(int fd) {
  uint64_t count = 0;
  uint8_t bytes[4096];
  for (;;) {
    ssize_t read_count = read(fd, bytes, sizeof(bytes));
    if (read_count < 0 && errno == EINTR) {
      continue;
    }
    if (read_count < 0) {
      count = UINT32_MAX;
      break;
    }
    if (!read_count) {
      break;
    }
    if (count + (uint64_t)read_count > UINT32_MAX) {
      count = UINT32_MAX;
      break;
    }
    count += (uint64_t)read_count;
  }
  return count;
}

static uint64_t wait_test_child(pid_t child) {
  int status = 0;
  pid_t waited = -1;
  do {
    waited = waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (waited != child || !WIFEXITED(status)) {
    return UINT64_MAX;
  }
  return ((uint64_t)WEXITSTATUS(status) << 32U);
}

extern uint64_t kamerton_mojo_test_process(const char *binary, const char *verb,
                                           const char *request,
                                           const char *report) {
  int output[2];
  if (pipe2(output, O_CLOEXEC)) {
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
  uint64_t count = capture_test_stdout(output[0]);
  close(output[0]);
  uint64_t result = wait_test_child(child);
  return result == UINT64_MAX ? UINT64_MAX : result | count;
}
