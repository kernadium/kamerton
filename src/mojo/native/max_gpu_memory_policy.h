/* Single-source, set-once MAX AsyncRT memory-manager default: disable upfront
 * GTT pool reservation unless the caller already configured the env var. */
#ifndef KAMERTON_MAX_GPU_MEMORY_POLICY_H
#define KAMERTON_MAX_GPU_MEMORY_POLICY_H

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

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

#endif
