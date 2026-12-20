/* Standalone CPU-only transport stub without HIP/HSA headers.
 * Every GPU cache query fails closed; GPU capability is never claimed. */
#include "max_gpu_query_abi.h"

#include "max_gpu_memory_policy.h"

void *kamerton_mojo_max_cache_capture(int32_t ordinal) {
  (void)ordinal;
  return NULL;
}

int64_t kamerton_mojo_max_cache_word(void *handle, uint32_t field,
                                     uint32_t index) {
  (void)handle;
  (void)field;
  (void)index;
  return -1;
}

int64_t kamerton_mojo_max_cache_bytes(uint32_t field, void *handle,
                                      uint32_t index, uint8_t *bytes,
                                      uint64_t capacity) {
  (void)field;
  (void)handle;
  (void)index;
  (void)bytes;
  (void)capacity;
  return -1;
}

void kamerton_mojo_max_cache_release(void *handle) { (void)handle; }
