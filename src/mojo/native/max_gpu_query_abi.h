/* SDK-free ABI declarations shared by mixed and standalone CPU Mojo builds. */
#ifndef KAMERTON_MAX_GPU_QUERY_ABI_H
#define KAMERTON_MAX_GPU_QUERY_ABI_H

#include <stddef.h>
#include <stdint.h>

void *kamerton_mojo_max_cache_capture(int32_t ordinal);
int64_t kamerton_mojo_max_cache_word(void *handle, uint32_t field,
                                     uint32_t index);
int64_t kamerton_mojo_max_cache_bytes(uint32_t field, void *handle,
                                      uint32_t index, uint8_t *bytes,
                                      uint64_t capacity);
void kamerton_mojo_max_cache_release(void *handle);
int32_t kamerton_mojo_max_gpu_apply_default_memory_policy(void);

#endif
