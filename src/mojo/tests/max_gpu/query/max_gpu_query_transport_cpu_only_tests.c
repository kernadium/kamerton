/* Standalone CPU-only query transport refusal and sentinel-buffer controls. */
#include "../../../native/max_gpu_query_abi.h"
#include <assert.h>
#ifdef NDEBUG
#error "CPU-only query transport controls require active assertions"
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_refusal_leaves_sentinel_untouched(void) {
  enum { SENTINEL_BYTES = 64 };
  uint8_t buffer[SENTINEL_BYTES];
  uint8_t expected[SENTINEL_BYTES];
  memset(buffer, 0xA5, sizeof(buffer));
  memset(expected, 0xA5, sizeof(expected));

  assert(kamerton_mojo_max_cache_capture(0) == NULL);
  assert(kamerton_mojo_max_cache_capture(-1) == NULL);
  assert(kamerton_mojo_max_cache_word(NULL, 0U, 0U) == -1);
  assert(kamerton_mojo_max_cache_word(buffer, 3U, 7U) == -1);
  assert(kamerton_mojo_max_cache_bytes(0U, NULL, 0U, buffer, sizeof(buffer)) ==
         -1);
  assert(memcmp(buffer, expected, sizeof(buffer)) == 0);
  assert(kamerton_mojo_max_cache_bytes(3U, buffer, 1U, buffer,
                                       sizeof(buffer)) == -1);
  assert(memcmp(buffer, expected, sizeof(buffer)) == 0);
  assert(kamerton_mojo_max_cache_bytes(0U, NULL, 0U, buffer, 0U) == -1);
  assert(memcmp(buffer, expected, sizeof(buffer)) == 0);
  assert(kamerton_mojo_max_cache_bytes(0U, NULL, 0U, NULL, sizeof(buffer)) ==
         -1);
  kamerton_mojo_max_cache_release(NULL);
}

static void check_default_memory_policy(void) {
  const char *name = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT";
  assert(unsetenv(name) == 0);
  assert(kamerton_mojo_max_gpu_apply_default_memory_policy() == 0);
  const char *applied = getenv(name);
  assert(applied != NULL && strcmp(applied, "0") == 0);

  assert(setenv(name, "42", 1) == 0);
  assert(kamerton_mojo_max_gpu_apply_default_memory_policy() == 0);
  const char *preserved = getenv(name);
  assert(preserved != NULL && strcmp(preserved, "42") == 0);
  assert(unsetenv(name) == 0);
}

int main(void) {
  check_refusal_leaves_sentinel_untouched();
  check_default_memory_policy();
  puts("PASS CPU-only query transport refusal, sentinel buffer, and memory "
       "policy controls");
  return 0;
}
