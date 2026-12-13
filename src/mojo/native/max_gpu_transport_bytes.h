/* Private bounded C string-to-caller-buffer copy helper shared by Mojo MAX
 * query and link native transports. */
#ifndef KAMERTON_MAX_GPU_TRANSPORT_BYTES_H
#define KAMERTON_MAX_GPU_TRANSPORT_BYTES_H

#include <stdint.h>
#include <string.h>

static int64_t copy_transport_c_string(const char *value, uint8_t *bytes,
                                       uint64_t capacity) {
  const uint8_t *source = (const uint8_t *)value;
  size_t count = strlen(value);
  if (count > capacity) {
    return -1;
  }
  if (count > 0) {
    memcpy(bytes, source, count);
  }
  return (int64_t)count;
}

#endif
