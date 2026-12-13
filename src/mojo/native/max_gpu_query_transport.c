/* Non-numerical HIP/HSA query transport; Mojo owns capability semantics.
 * Cache records remain partial observations, never synthesized capacities.
 * The selected versioned ROCr provider uses a borrowed cache-name pointer;
 * header declarations alone do not establish that runtime ABI. */
#include "max_gpu_query_transport.h"
#include "max_gpu_cache_name_read.h"
#include "max_gpu_transport_bytes.h"
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const uint32_t observed_hip_library = 1U;
static const uint32_t observed_hsa_library = 2U;
static const uint32_t observed_pci = 4U;
static const uint32_t observed_parsed_pci = 8U;
static const uint32_t observed_hip_owner = 16U;
static const uint32_t observed_hsa_owner = 32U;
static const uint32_t observed_agent_line = 64U;

int mojo_cache_fail(MaxCacheCapture *capture, const char *stage,
                    int64_t status) {
  if (!capture->failure_stage) {
    capture->failure_stage = stage;
    capture->failure_status = status;
  }
  return -1;
}

int mojo_cache_reserve(MaxCacheCapture *capture) {
  size_t limit = capture->storage_byte_budget / sizeof(MaxCacheRecord);
  size_t required = (size_t)capture->count + 1;
  if (required > limit) {
    return mojo_cache_fail(capture, "hsa_cache_storage_byte_budget", -1);
  }
  if (required <= capture->record_capacity) {
    return 0;
  }
  size_t capacity = capture->record_capacity ? capture->record_capacity : 16;
  if (capacity > limit) {
    capacity = limit;
  }
  while (capacity < required) {
    capacity = capacity > limit / 2 ? limit : capacity * 2;
  }
  MaxCacheRecord *records =
      realloc(capture->records, capacity * sizeof(*records));
  if (!records) {
    return mojo_cache_fail(capture, "hsa_cache_storage_allocation", -1);
  }
  capture->records = records;
  capture->record_capacity = capacity;
  return 0;
}

int mojo_cache_parse_pci(const char *pci, MaxCacheCapture *capture) {
  if (!pci) {
    return -1;
  }
  const unsigned long limits[] = {UINT32_MAX, 255, 31, 7};
  const char separators[] = {':', ':', '.', '\0'};
  uint32_t fields[4] = {0};
  const char *cursor = pci;
  for (size_t index = 0; index < 4; ++index) {
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(cursor, &end, 16);
    if (errno != 0 || end == cursor || *end != separators[index] ||
        value > limits[index]) {
      return -1;
    }
    fields[index] = (uint32_t)value;
    cursor = end + (index < 3 ? 1 : 0);
  }
  char canonical[64];
  if (snprintf(canonical, sizeof(canonical), "%04x:%02x:%02x.%x", fields[0],
               fields[1], fields[2], fields[3]) <= 0 ||
      strcasecmp(canonical, pci) != 0) {
    return -1;
  }
  capture->domain = fields[0];
  capture->bdf = (fields[1] << 8U) | (fields[2] << 3U) | fields[3];
  return 0;
}

void mojo_cache_match_pci(MaxCacheCapture *capture, hsa_agent_t agent,
                          uint32_t domain, uint32_t bdf) {
  if (capture->domain != domain || capture->bdf != bdf) {
    return;
  }
  ++capture->matches;
  capture->selected = agent;
}

hsa_status_t mojo_cache_agent(hsa_agent_t agent, void *opaque) {
  MaxCacheCapture *capture = opaque;
  hsa_device_type_t kind = (hsa_device_type_t)-1;
  hsa_status_t status =
      capture->agent_info(agent, HSA_AGENT_INFO_DEVICE, &kind);
  if (status != HSA_STATUS_SUCCESS) {
    mojo_cache_fail(capture, "hsa_agent_device_query", status);
    capture->query_failed = 1;
    return HSA_STATUS_SUCCESS;
  }
  if (kind != HSA_DEVICE_TYPE_CPU && kind != HSA_DEVICE_TYPE_GPU &&
      kind != HSA_DEVICE_TYPE_DSP && kind != HSA_DEVICE_TYPE_AIE) {
    mojo_cache_fail(capture, "hsa_agent_device_type_unwritten_or_invalid", -1);
    capture->query_failed = 1;
    return HSA_STATUS_SUCCESS;
  }
  if (kind != HSA_DEVICE_TYPE_GPU) {
    return HSA_STATUS_SUCCESS;
  }
  uint32_t domain = UINT32_MAX;
  uint32_t bdf = UINT32_MAX;
  status = capture->agent_info(
      agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain);
  if (status == HSA_STATUS_SUCCESS) {
    status = capture->agent_info(
        agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
  }
  if (status != HSA_STATUS_SUCCESS) {
    mojo_cache_fail(capture, "hsa_agent_full_pci_query", status);
    /* An unidentified GPU could be the selected one or a partition of it. */
    capture->query_failed = 1;
    return HSA_STATUS_SUCCESS;
  }
  mojo_cache_match_pci(capture, agent, domain, bdf);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t mojo_cache_record(hsa_cache_t cache, void *opaque) {
  MaxCacheCapture *capture = opaque;
  if (mojo_cache_reserve(capture)) {
    capture->query_failed = 1;
    return HSA_STATUS_INFO_BREAK;
  }
  MaxCacheRecord *record = &capture->records[capture->count++];
  memset(record, 0, sizeof(*record));
  record->level_status =
      capture->cache_info(cache, HSA_CACHE_INFO_LEVEL, &record->level);
  record->size_status =
      capture->cache_info(cache, HSA_CACHE_INFO_SIZE, &record->size);
  uint32_t name_size = UINT32_MAX;
  record->name_status = -1; /* Not called if length/bound admission fails. */
  record->name_length_status =
      capture->cache_info(cache, HSA_CACHE_INFO_NAME_LENGTH, &name_size);
  if (record->name_length_status != HSA_STATUS_SUCCESS) {
    mojo_cache_fail(capture, "hsa_cache_name_length_query",
                    record->name_length_status);
    capture->query_failed = 1;
  } else if (name_size >= max_cache_name) {
    mojo_cache_fail(capture, "hsa_cache_name_bound", -1);
    capture->query_failed = 1;
  } else {
    /* Selected ROCR_1 writes a borrowed pointer, unlike the header's array
     * description. Supply aligned full-capacity storage for either write ABI;
     * do not infer header-array compatibility or decode an array as a name. */
    MaxCacheNameOutput output = {0};
    record->name_status =
        capture->cache_info(cache, HSA_CACHE_INFO_NAME, output.bytes);
    if (record->name_status != HSA_STATUS_SUCCESS) {
      mojo_cache_fail(capture, "hsa_cache_name_query", record->name_status);
      capture->query_failed = 1;
    } else if (copy_borrowed_cache_name(record->name, output.pointer,
                                        name_size)) {
      mojo_cache_fail(capture, "rocr_cache_name_pointer_or_length", -1);
      capture->query_failed = 1;
    }
  }
  return HSA_STATUS_SUCCESS;
}

static int symbol_library(void *symbol, char *path) {
  Dl_info information;
  if (!symbol || !dladdr(symbol, &information) || !information.dli_fname ||
      !realpath(information.dli_fname, path)) {
    return -1;
  }
  return 0;
}

static int capture_selected_caches(MaxCacheCapture *capture,
                                   MaxHsaAgentIterator iterate_agents,
                                   MaxHsaCacheIterator iterate_caches) {
  hsa_status_t status = iterate_agents(mojo_cache_agent, capture);
  int valid = status == HSA_STATUS_SUCCESS && !capture->query_failed;
  if (!valid) {
    mojo_cache_fail(capture, "hsa_agent_enumeration", status);
  }
  if (valid && capture->matches != 1) {
    mojo_cache_fail(capture, "hsa_full_pci_owner_not_unique", -1);
    valid = 0;
  }
  if (valid) {
    capture->observed_fields |= observed_hsa_owner;
    capture->agent_cacheline_status = capture->agent_info(
        capture->selected, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_CACHELINE_SIZE,
        &capture->agent_cacheline);
    capture->observed_fields |= observed_agent_line;
    status = iterate_caches(capture->selected, mojo_cache_record, capture);
    valid = status == HSA_STATUS_SUCCESS && !capture->query_failed;
    if (!valid) {
      mojo_cache_fail(capture, "hsa_cache_enumeration", status);
    }
  }
  return valid;
}

static int capture_cache_on_agent(MaxCacheCapture *capture, void *hsa) {
  hsa_status_t (*initialize)(void) = dlsym(hsa, "hsa_init");
  hsa_status_t (*shutdown_runtime)(void) = dlsym(hsa, "hsa_shut_down");
  MaxHsaAgentIterator iterate_agents = dlsym(hsa, "hsa_iterate_agents");
  MaxHsaCacheIterator iterate_caches = dlsym(hsa, "hsa_agent_iterate_caches");
  capture->agent_info = dlsym(hsa, "hsa_agent_get_info");
  /* Select the known ROCr symbol version; never probe a different vendor's
   * array-returning ABI with a pointer-sized out parameter. */
  capture->cache_info = dlvsym(hsa, "hsa_cache_get_info", "ROCR_1");
  if (!initialize || !shutdown_runtime || !iterate_agents || !iterate_caches ||
      !capture->agent_info || !capture->cache_info ||
      symbol_library((void *)capture->cache_info, capture->hsa_library)) {
    return mojo_cache_fail(capture, "hsa_symbol_or_library_binding", -1);
  }
  capture->observed_fields |= observed_hsa_library;
  hsa_status_t status = initialize();
  if (status != HSA_STATUS_SUCCESS) {
    return mojo_cache_fail(capture, "hsa_init", status);
  }
  int valid = capture_selected_caches(capture, iterate_agents, iterate_caches);
  /* Balance only this query's reference; never shut down another owner's
   * reference. */
  status = shutdown_runtime();
  if (status != HSA_STATUS_SUCCESS) {
    mojo_cache_fail(capture, "hsa_shutdown_reference", status);
    valid = 0;
  }
  /* valid is produced only by C comparisons/logical operators or assigned 0. */
  return valid - 1;
}

static int bind_hip_query(MaxCacheCapture *capture, void *hip,
                          MaxHipQueryApi *api) {
  api->get_pci = dlsym(hip, "hipDeviceGetPCIBusId");
  api->by_pci = dlsym(hip, "hipDeviceGetByPCIBusId");
  api->device_count = dlsym(hip, "hipGetDeviceCount");
  if (!api->get_pci || !api->by_pci || !api->device_count ||
      symbol_library((void *)api->get_pci, capture->hip_library)) {
    return mojo_cache_fail(capture, "hip_symbol_or_library_binding", -1);
  }
  capture->observed_fields |= observed_hip_library;
  return 0;
}

static int capture_hip_owner(MaxCacheCapture *capture,
                             const MaxHipQueryApi *api, int32_t ordinal) {
  int count = -1;
  int reverse_ordinal = -1;
  int status = api->device_count(&count);
  if (status != 0 || count != 1 || ordinal != 0) {
    return mojo_cache_fail(capture, "hip_selected_single_owner_count", status);
  }
  status = api->get_pci(capture->pci, sizeof(capture->pci), ordinal);
  if (status != 0) {
    return mojo_cache_fail(capture, "hip_full_pci_query", status);
  }
  capture->observed_fields |= observed_pci;
  if (mojo_cache_parse_pci(capture->pci, capture)) {
    return mojo_cache_fail(capture, "hip_full_pci_parse", -1);
  }
  capture->observed_fields |= observed_parsed_pci;
  status = api->by_pci(&reverse_ordinal, capture->pci);
  if (status != 0 || reverse_ordinal != ordinal) {
    return mojo_cache_fail(capture, "hip_full_pci_reverse_owner", status);
  }
  capture->observed_fields |= observed_hip_owner;
  return 0;
}

static void recheck_hip_owner(MaxCacheCapture *capture,
                              const MaxHipQueryApi *api, int32_t ordinal) {
  char after[sizeof(capture->pci)] = {0};
  int status = api->get_pci(after, sizeof(after), ordinal);
  if (status != 0 || strcmp(after, capture->pci) != 0) {
    mojo_cache_fail(capture, "hip_full_pci_owner_changed", status);
    return;
  }
  int count = -1;
  status = api->device_count(&count);
  if (status != 0 || count != 1) {
    mojo_cache_fail(capture, "hip_single_owner_count_changed", status);
  }
}

static int cache_libraries_loaded(MaxCacheCapture *capture,
                                  const MaxCacheLibraries *libraries) {
  if (!libraries->hip || !libraries->hsa) {
    return mojo_cache_fail(
        capture, !libraries->hip ? "hip_library_load" : "hsa_library_load", -1);
  }
  return 0;
}

extern void *kamerton_mojo_max_cache_capture(int32_t ordinal) {
  if (ordinal < 0) {
    return 0;
  }
  MaxCacheCapture *capture = calloc(1, sizeof(*capture));
  if (!capture) {
    return 0;
  }
  capture->storage_byte_budget = max_cache_capture_bytes;
  capture->failure_status = -1;
  void *hip = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
  void *hsa = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_LOCAL);
  const MaxCacheLibraries libraries = {hip, hsa};
  if (cache_libraries_loaded(capture, &libraries)) {
    goto finish;
  }
  MaxHipQueryApi api;
  if (bind_hip_query(capture, hip, &api) ||
      capture_hip_owner(capture, &api, ordinal)) {
    goto finish;
  }
  if (capture_cache_on_agent(capture, hsa)) {
    goto finish;
  }
  recheck_hip_owner(capture, &api, ordinal);
finish:
  if (hsa) {
    dlclose(hsa);
  }
  if (hip) {
    dlclose(hip);
  }
  capture->agent_info = NULL;
  capture->cache_info = NULL;
  /* Return partial observations with explicit failure, not a success verdict.
   */
  return capture;
}

static int64_t cache_owner_word(const MaxCacheCapture *capture,
                                uint32_t field) {
  const int64_t identity[] = {
      capture->domain,
      capture->bdf,
      capture->matches,
      capture->count,
  };
  if (field < 4) {
    return identity[field];
  }
  const int64_t query[] = {
      capture->agent_cacheline,
      capture->agent_cacheline_status,
      capture->observed_fields,
      capture->failure_status,
  };
  if (field >= 8 && field <= 11) {
    return query[field - 8];
  }
  if (field == 14) {
    return (int64_t)capture->storage_byte_budget;
  }
  if (field == 15) {
    return sizeof(MaxCacheRecord);
  }
  return -1;
}

static int64_t cache_record_word(const MaxCacheRecord *record, uint32_t field) {
  const int64_t facts[] = {
      record->level,
      record->size,
      record->level_status,
      record->size_status,
  };
  if (field >= 4 && field <= 7) {
    return facts[field - 4];
  }
  if (field == 12) {
    return record->name_length_status;
  }
  if (field == 13) {
    return record->name_status;
  }
  return -1;
}

extern int64_t kamerton_mojo_max_cache_word(void *handle, uint32_t field,
                                            uint32_t index) {
  const MaxCacheCapture *capture = handle;
  if (!capture) {
    return -1;
  }
  if ((field >= 4 && field <= 7) || field == 12 || field == 13) {
    if (index >= capture->count) {
      return -1;
    }
    return cache_record_word(&capture->records[index], field);
  }
  return cache_owner_word(capture, field);
}

extern int64_t kamerton_mojo_max_cache_bytes(uint32_t field, void *handle,
                                             uint32_t index, uint8_t *bytes,
                                             uint64_t capacity) {
  const MaxCacheCapture *capture = handle;
  if (!capture) {
    return -1;
  }
  const char *texts[] = {
      capture->pci,
      capture->hip_library,
      capture->hsa_library,
      NULL,
      capture->failure_stage ? capture->failure_stage : "",
  };
  if (field >= sizeof(texts) / sizeof(texts[0])) {
    return -1;
  }
  const char *value = texts[field];
  if (field == 3) {
    if (index >= capture->count) {
      return -1;
    }
    value = capture->records[index].name_status == HSA_STATUS_SUCCESS
                ? capture->records[index].name
                : "";
  }
  return copy_transport_c_string(value, bytes, capacity);
}

extern void kamerton_mojo_max_cache_release(void *handle) {
  MaxCacheCapture *capture = handle;
  if (capture) {
    free(capture->records);
  }
  free(capture);
}

/* Single-source, set-once MAX AsyncRT memory-manager default: disable upfront
 * GTT pool reservation unless the caller already configured the env var. */
extern int32_t kamerton_mojo_max_gpu_apply_default_memory_policy(void) {
  static pthread_mutex_t policy_mutex = PTHREAD_MUTEX_INITIALIZER;
  static int applied = 0;
  static int32_t policy_status = 0;
  if (pthread_mutex_lock(&policy_mutex) != 0) {
    return -1;
  }
  if (!applied) {
    policy_status = setenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT",
                           "0", 0) == 0
                        ? 0
                        : -1;
    applied = 1;
  }
  int32_t observed = policy_status;
  (void)pthread_mutex_unlock(&policy_mutex);
  return observed;
}
