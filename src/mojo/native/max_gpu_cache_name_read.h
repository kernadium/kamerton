/* Private Linux-only bounded read for the selected ROCr borrowed-name ABI. */
#ifndef KAMERTON_MAX_GPU_CACHE_NAME_READ_H
#define KAMERTON_MAX_GPU_CACHE_NAME_READ_H

#include "max_gpu_query_transport.h"
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

typedef union {
  const char *pointer;
  unsigned char bytes[max_cache_name];
} MaxCacheNameOutput;

static int copy_borrowed_cache_name(char *destination, const char *borrowed,
                                    uint32_t name_size) {
  if (!destination || !borrowed || name_size >= max_cache_name) {
    return -1;
  }
  /* Linux-only bounded self-read: even a mismatched provider's pointer bytes
   * cannot cause an unchecked user-space dereference. No device call occurs.
   * ENOSYS/permission denial/short reads all fail closed below. */
  char staged[max_cache_name];
  size_t count = (size_t)name_size + 1;
  struct iovec local = {.iov_base = staged, .iov_len = count};
  struct iovec remote = {.iov_base = (void *)borrowed, .iov_len = count};
  ssize_t copied = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  if (copied != (ssize_t)count || strnlen(staged, count) != name_size) {
    return -1;
  }
  memcpy(destination, staged, count);
  return 0;
}

#endif
