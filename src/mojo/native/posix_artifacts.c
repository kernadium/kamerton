/* POSIX file-descriptor glue only. Mojo owns all protocol, hashing and engine
 * semantics. */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  int parent_fd;
  int file_fd;
  dev_t device;
  ino_t inode;
  int published;
  int temporary_removed;
  char parent[PATH_MAX];
  char leaf[NAME_MAX + 1];
  char temporary[80];
} MojoArtifactStage;

static int valid_directory_component(const char *start, size_t width) {
  return width && width <= NAME_MAX && !(width == 1 && start[0] == '.') &&
         !(width == 2 && start[0] == '.' && start[1] == '.');
}

static int open_directory_component(int current, const char *component,
                                    int create) {
  int next = openat(current, component,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (next < 0 && errno == ENOENT && create) {
    if (mkdirat(current, component, 0777) != 0 && errno != EEXIST) {
      return -1;
    }
    next = openat(current, component,
                  O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  }
  return next;
}

static int directory(const char *absolute, int create) {
  if (!absolute || absolute[0] != '/' || strlen(absolute) >= PATH_MAX) {
    return -1;
  }
  int current = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (current < 0) {
    return -1;
  }
  const char *start = absolute + 1;
  while (*start) {
    const char *end = strchr(start, '/');
    size_t width = end ? (size_t)(end - start) : strlen(start);
    if (!valid_directory_component(start, width)) {
      close(current);
      errno = EINVAL;
      return -1;
    }
    char component[NAME_MAX + 1];
    memcpy(component, start, width);
    component[width] = '\0';
    int next = open_directory_component(current, component, create);
    int reason = errno;
    close(current);
    if (next < 0) {
      errno = reason;
      return -1;
    }
    current = next;
    if (!end) {
      break;
    }
    start = end + 1;
  }
  return current;
}

static int split(const char *path, char *parent, char *leaf) {
  if (!path || path[0] != '/' || strlen(path) >= PATH_MAX) {
    return -1;
  }
  const char *separator = strrchr(path, '/');
  size_t prefix = (size_t)(separator - path);
  size_t width = strlen(separator + 1);
  if (!width || width > NAME_MAX || strcmp(separator + 1, ".") == 0 ||
      strcmp(separator + 1, "..") == 0) {
    return -1;
  }
  if (!prefix) {
    strcpy(parent, "/");
  } else {
    memcpy(parent, path, prefix);
    parent[prefix] = '\0';
  }
  memcpy(leaf, separator + 1, width + 1);
  return 0;
}

extern int64_t kamerton_mojo_fs_cwd(uint8_t *buffer, uint64_t capacity) {
  if (!capacity || capacity > SIZE_MAX ||
      !getcwd((char *)buffer, (size_t)capacity)) {
    return -1;
  }
  return (int64_t)strlen((char *)buffer);
}

extern int32_t kamerton_mojo_fs_directory(const char *absolute) {
  int fd = directory(absolute, 0);
  if (fd < 0) {
    return -1;
  }
  return close(fd);
}

extern int32_t kamerton_mojo_fs_create_directories(const char *absolute) {
  int fd = directory(absolute, 1);
  if (fd < 0) {
    return -1;
  }
  return close(fd);
}

extern int32_t kamerton_mojo_fs_exists(const char *absolute) {
  char parent[PATH_MAX];
  char leaf[NAME_MAX + 1];
  if (split(absolute, parent, leaf)) {
    return -1;
  }
  int fd = directory(parent, 0);
  if (fd < 0) {
    return errno == ENOENT ? 0 : -1;
  }
  struct stat metadata;
  int result = fstatat(fd, leaf, &metadata, AT_SYMLINK_NOFOLLOW);
  int reason = errno;
  close(fd);
  if (result == 0) {
    return 1;
  }
  return reason == ENOENT ? 0 : -1;
}

extern int32_t kamerton_mojo_fs_open_read(const char *absolute) {
  char parent[PATH_MAX];
  char leaf[NAME_MAX + 1];
  if (split(absolute, parent, leaf)) {
    return -1;
  }
  int parent_fd = directory(parent, 0);
  if (parent_fd < 0) {
    return -1;
  }
  int fd = openat(parent_fd, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  close(parent_fd);
  if (fd < 0) {
    return -1;
  }
  struct stat metadata;
  if (fstat(fd, &metadata) || !S_ISREG(metadata.st_mode) ||
      metadata.st_size < 0) {
    close(fd);
    return -1;
  }
  return fd;
}

extern int32_t kamerton_mojo_fs_open_executed_application(void) {
  /* This kernel-owned link identifies the running image, not argv or a mutable
   * caller path. */
  int fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return -1;
  }
  struct stat metadata;
  if (fstat(fd, &metadata) || !S_ISREG(metadata.st_mode) ||
      metadata.st_size <= 0) {
    close(fd);
    return -1;
  }
  return fd;
}

extern int64_t kamerton_mojo_fs_executed_application_path(uint8_t *bytes,
                                                          uint64_t capacity) {
  if (!capacity || capacity > SSIZE_MAX) {
    return -1;
  }
  ssize_t count = readlink("/proc/self/exe", (char *)bytes, (size_t)capacity);
  return count < 0 || (uint64_t)count == capacity ? -1 : count;
}

/* Non-numerical environment capture: -2 is unset, -1 is failure, and a
 * nonnegative count is present (including an empty value). */
extern int64_t kamerton_mojo_environment_copy(const char *name, uint8_t *bytes,
                                              uint64_t capacity) {
  const char *value = getenv(name);
  if (!value) {
    return -2;
  }
  size_t count = strlen(value);
  if (count > capacity || count > INT64_MAX) {
    return -1;
  }
  /* Preserve presence and the exact non-terminated environment byte extent. */
  for (size_t offset = 0; offset < count; ++offset) {
    bytes[offset] = (uint8_t)value[offset];
  }
  return (int64_t)count;
}

/* Current-host identity transport only; no CPU feature or topology claim. */
extern int64_t kamerton_mojo_cpu_hostname_copy(uint8_t *bytes,
                                               uint64_t capacity) {
  if (!bytes || !capacity || capacity > INT64_MAX ||
      gethostname((char *)bytes, (size_t)capacity) != 0) {
    return -1;
  }
  size_t count = strnlen((const char *)bytes, (size_t)capacity);
  return !count || count == capacity ? -1 : (int64_t)count;
}

extern int64_t kamerton_mojo_fs_size(int32_t fd) {
  struct stat metadata;
  if (fstat(fd, &metadata) || !S_ISREG(metadata.st_mode) ||
      metadata.st_size < 0) {
    return -1;
  }
  return metadata.st_size;
}

extern int64_t kamerton_mojo_fs_read(int32_t fd, uint8_t *bytes,
                                     uint64_t count) {
  if (count > SSIZE_MAX) {
    return -1;
  }
  ssize_t result = -1;
  do {
    result = read(fd, bytes, (size_t)count);
  } while (result < 0 && errno == EINTR);
  return result;
}

extern int64_t kamerton_mojo_fs_write(int32_t fd, const uint8_t *bytes,
                                      uint64_t count) {
  if (count > SSIZE_MAX) {
    return -1;
  }
  ssize_t result = -1;
  do {
    result = write(fd, bytes, (size_t)count);
  } while (result < 0 && errno == EINTR);
  return result;
}

extern int32_t kamerton_mojo_fs_close(int32_t fd) { return close(fd); }

/* Keep the private protocol endpoints out of provider children. All framing and
 * session semantics stay in the Mojo family runner, not this descriptor seam.
 */
extern int32_t kamerton_mojo_session_duplicate(int32_t fd) {
  return fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
}

extern int32_t kamerton_mojo_session_redirect_stdout(void) {
  /* A closed response pipe is an ordinary I/O failure, never process death
   * between a completed RUN and its terminal publication. */
  if (signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
    return -1;
  }
  return dup2(STDERR_FILENO, STDOUT_FILENO) < 0 ? -1 : 0;
}

extern int32_t kamerton_mojo_fs_sync(int32_t fd) { return fsync(fd); }
extern int32_t kamerton_mojo_fs_rewind(int32_t fd) {
  return lseek(fd, 0, SEEK_SET) == 0 ? 0 : -1;
}

static int random_temporary_name(MojoArtifactStage *stage) {
  uint64_t nonce[2];
  ssize_t random_count = -1;
  do {
    random_count = getrandom(nonce, sizeof(nonce), 0);
  } while (random_count < 0 && errno == EINTR);
  if (random_count != sizeof(nonce)) {
    return -1;
  }
  int length =
      snprintf(stage->temporary, sizeof(stage->temporary),
               ".kamerton-mojo-%016llx%016llx.tmp",
               (unsigned long long)nonce[0], (unsigned long long)nonce[1]);
  if (length < 0 || (size_t)length >= sizeof(stage->temporary)) {
    return -1;
  }
  return 0;
}

static int open_stage_temporary(MojoArtifactStage *stage) {
  for (int attempt = 0; attempt < 16; ++attempt) {
    if (random_temporary_name(stage)) {
      return -1;
    }
    stage->file_fd =
        openat(stage->parent_fd, stage->temporary,
               O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (stage->file_fd >= 0) {
      break;
    }
    if (errno != EEXIST) {
      return -1;
    }
  }
  if (stage->file_fd < 0) {
    return -1;
  }
  return 0;
}

static void discard_unpublished_stage(MojoArtifactStage *stage) {
  if (stage->file_fd >= 0) {
    close(stage->file_fd);
    unlinkat(stage->parent_fd, stage->temporary, 0);
  }
  if (stage->parent_fd >= 0) {
    close(stage->parent_fd);
  }
  free(stage);
}

extern void *kamerton_mojo_fs_stage(const char *absolute) {
  MojoArtifactStage *stage = calloc(1, sizeof(*stage));
  if (!stage) {
    return 0;
  }
  stage->parent_fd = stage->file_fd = -1;
  if (split(absolute, stage->parent, stage->leaf)) {
    goto failure;
  }
  stage->parent_fd = directory(stage->parent, 1);
  if (stage->parent_fd < 0) {
    goto failure;
  }
  if (open_stage_temporary(stage)) {
    goto failure;
  }
  struct stat metadata;
  if (fstat(stage->file_fd, &metadata)) {
    goto failure;
  }
  stage->device = metadata.st_dev;
  stage->inode = metadata.st_ino;
  return stage;
failure:
  discard_unpublished_stage(stage);
  return 0;
}

extern int32_t kamerton_mojo_fs_stage_fd(void *handle) {
  MojoArtifactStage *stage = handle;
  return stage->file_fd;
}

static int owned(MojoArtifactStage *stage, const char *leaf) {
  struct stat metadata;
  return !fstatat(stage->parent_fd, leaf, &metadata, AT_SYMLINK_NOFOLLOW) &&
         S_ISREG(metadata.st_mode) && metadata.st_dev == stage->device &&
         metadata.st_ino == stage->inode;
}

static int same_directory_identity(MojoArtifactStage *stage, int fresh) {
  struct stat current;
  struct stat retained;
  return !fstat(fresh, &current) && !fstat(stage->parent_fd, &retained) &&
         current.st_dev == retained.st_dev && current.st_ino == retained.st_ino;
}

extern int32_t kamerton_mojo_fs_publish(void *handle) {
  MojoArtifactStage *stage = handle;
  int fresh = directory(stage->parent, 0);
  if (fresh < 0) {
    return -1;
  }
  int same = same_directory_identity(stage, fresh);
  close(fresh);
  if (!same || stage->published || !owned(stage, stage->temporary)) {
    return -1;
  }
  if (linkat(stage->parent_fd, stage->temporary, stage->parent_fd, stage->leaf,
             0)) {
    return -1;
  }
  stage->published = 1;
  if (!owned(stage, stage->leaf) || !owned(stage, stage->temporary) ||
      unlinkat(stage->parent_fd, stage->temporary, 0)) {
    return -1;
  }
  stage->temporary_removed = 1;
  return fsync(stage->parent_fd);
}

static int discard_stage_temporary(MojoArtifactStage *stage) {
  return !stage->temporary_removed &&
         (!owned(stage, stage->temporary) ||
          unlinkat(stage->parent_fd, stage->temporary, 0));
}

extern int32_t kamerton_mojo_fs_release(void *handle, int32_t rollback) {
  MojoArtifactStage *stage = handle;
  int failed = 0;
  if (rollback && stage->published &&
      (!owned(stage, stage->leaf) ||
       unlinkat(stage->parent_fd, stage->leaf, 0))) {
    failed = 1;
  }
  if (discard_stage_temporary(stage)) {
    failed = 1;
  }
  if (rollback && fsync(stage->parent_fd)) {
    failed = 1;
  }
  /* File and namespace durability were proven by fsync before the report commit
   * marker. */
  close(stage->file_fd);
  close(stage->parent_fd);
  free(stage);
  return failed ? -1 : 0;
}
