/* Engine-owned HIP/HSA cache query transport declarations. */
#ifndef KAMERTON_MAX_GPU_QUERY_TRANSPORT_H
#define KAMERTON_MAX_GPU_QUERY_TRANSPORT_H

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

/* Host storage budget, not a device/cache instance-count assertion. */
enum { max_cache_capture_bytes = 8 * 1024 * 1024, max_cache_name = 4096 };
typedef struct {
  uint8_t level;
  uint32_t size;
  hsa_status_t level_status, size_status, name_length_status;
  int64_t name_status;
  char name[max_cache_name];
} MaxCacheRecord;
typedef struct {
  uint32_t domain, bdf, matches, count;
  uint32_t agent_cacheline;
  hsa_status_t agent_cacheline_status;
  int query_failed;
  uint32_t observed_fields;
  const char *failure_stage;
  int64_t failure_status;
  hsa_agent_t selected;
  char pci[64], hip_library[PATH_MAX], hsa_library[PATH_MAX];
  MaxCacheRecord *records;
  size_t record_capacity, storage_byte_budget;
  hsa_status_t (*agent_info)(hsa_agent_t, hsa_agent_info_t, void *);
  hsa_status_t (*cache_info)(hsa_cache_t, hsa_cache_info_t, void *);
} MaxCacheCapture;

typedef hsa_status_t (*MaxHsaAgentIterator)(
    hsa_status_t (*callback)(hsa_agent_t, void *), void *opaque);
typedef hsa_status_t (*MaxHsaCacheIterator)(
    hsa_agent_t agent, hsa_status_t (*callback)(hsa_cache_t, void *),
    void *opaque);
typedef struct {
  int (*get_pci)(char *, int, int);
  int (*by_pci)(int *, const char *);
  int (*device_count)(int *);
} MaxHipQueryApi;
typedef struct {
  void *hip, *hsa;
} MaxCacheLibraries;

/* Private transport/test composition, hidden from the dynamic symbol surface.
 */
int mojo_cache_fail(MaxCacheCapture *capture, const char *stage, int64_t status)
    __attribute__((visibility("hidden")));
int mojo_cache_reserve(MaxCacheCapture *capture)
    __attribute__((visibility("hidden")));
int mojo_cache_parse_pci(const char *pci, MaxCacheCapture *capture)
    __attribute__((visibility("hidden")));
void mojo_cache_match_pci(MaxCacheCapture *capture, hsa_agent_t agent,
                          uint32_t domain, uint32_t bdf)
    __attribute__((visibility("hidden")));
hsa_status_t mojo_cache_agent(hsa_agent_t agent, void *opaque)
    __attribute__((visibility("hidden")));
hsa_status_t mojo_cache_record(hsa_cache_t cache, void *opaque)
    __attribute__((visibility("hidden")));

void *kamerton_mojo_max_cache_capture(int32_t ordinal);
int64_t kamerton_mojo_max_cache_word(void *handle, uint32_t field,
                                     uint32_t index);
int64_t kamerton_mojo_max_cache_bytes(uint32_t field, void *handle,
                                      uint32_t index, uint8_t *bytes,
                                      uint64_t capacity);
void kamerton_mojo_max_cache_release(void *handle);
int32_t kamerton_mojo_max_gpu_apply_default_memory_policy(void);

#endif
