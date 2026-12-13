/* Host-only handles for the production decoder; never call capture/init. */
#include "../../../native/max_gpu_query_transport.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void extend_cache_fixture(MaxCacheCapture *capture, uint32_t fixture) {
  if (fixture == 4 || fixture == 5) {
    capture->storage_byte_budget = 70 * sizeof(MaxCacheRecord);
    while (capture->count < 70) {
      if (mojo_cache_reserve(capture)) {
        break;
      }
      capture->records[capture->count] = capture->records[0];
      ++capture->count;
    }
    if (fixture == 5) {
      /* Executed fixture exhaustion, not an HSA failure code. */
      mojo_cache_reserve(capture);
      capture->query_failed = 1;
    }
  }
}

static int populate_cache_fixture(MaxCacheCapture *capture, uint32_t fixture) {
  capture->observed_fields = 127;
  capture->matches = 1;
  // hardware: runtime_query capture_selected_caches fixture answer
  capture->agent_cacheline = 64;
  if (mojo_cache_reserve(capture)) {
    kamerton_mojo_max_cache_release(capture);
    return -1;
  }
  capture->count = 1;
  memset(capture->records, 0, sizeof(*capture->records));
  capture->records[0].level = 1;
  capture->records[0].size = 32768;
  strcpy(capture->records[0].name, "observed cache");
  if (fixture == 3) {
    capture->records[0].name[0] = (char)0xff;
    capture->records[0].name[1] = (char)0xfe;
    capture->records[0].name[2] = 0;
  }
  extend_cache_fixture(capture, fixture);
  return 0;
}

extern void *kamerton_mojo_test_cache_handle(uint32_t fixture) {
  MaxCacheCapture *capture = calloc(1, sizeof(*capture));
  if (!capture) {
    return 0;
  }
  capture->storage_byte_budget = max_cache_capture_bytes;
  capture->failure_status = -1;
  if (fixture == 0) {
    mojo_cache_fail(capture, "hip_library_load", -1);
  } else {
    strcpy(capture->hip_library, "/retained/libamdhip64.so");
    strcpy(capture->hsa_library, "/retained/libhsa-runtime64.so.1");
    strcpy(capture->pci, "0001:02:03.4");
    capture->domain = 1;
    capture->bdf = (2U << 8U) | (3U << 3U) | 4U;
    capture->observed_fields = 31;
    if (fixture == 1) {
      mojo_cache_fail(capture, "hsa_agent_full_pci_query",
                      HSA_STATUS_ERROR_INVALID_ARGUMENT);
    } else {
      if (populate_cache_fixture(capture, fixture)) {
        return 0;
      }
    }
  }
  return capture;
}
