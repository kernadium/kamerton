/* Pure host controls: never call capture/dlopen/HIP/HSA. */
#include "../../../native/max_gpu_query_transport.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* Schema-only API stubs; these controls never load/call a device runtime. */
static hsa_status_t failed_agent_info(hsa_agent_t agent,
                                      hsa_agent_info_t attribute, void *value) {
  (void)agent;
  (void)attribute;
  (void)value;
  return HSA_STATUS_ERROR_INVALID_ARGUMENT;
}

static hsa_status_t
non_gpu_agent_kind(hsa_agent_t agent, hsa_agent_info_t attribute, void *value) {
  assert(attribute == HSA_AGENT_INFO_DEVICE);
  const hsa_device_type_t kinds[] = {
      HSA_DEVICE_TYPE_CPU,
      HSA_DEVICE_TYPE_DSP,
      HSA_DEVICE_TYPE_AIE,
  };
  assert(agent.handle < sizeof(kinds) / sizeof(kinds[0]));
  *(hsa_device_type_t *)value = kinds[agent.handle];
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t
invalid_agent_kind(hsa_agent_t agent, hsa_agent_info_t attribute, void *value) {
  assert(attribute == HSA_AGENT_INFO_DEVICE);
  if (agent.handle == 124) {
    *(hsa_device_type_t *)value = (hsa_device_type_t)(HSA_DEVICE_TYPE_AIE + 1);
  } else if (agent.handle == 125) {
    *(hsa_device_type_t *)value = (hsa_device_type_t)12345;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t
partial_cache_info(hsa_cache_t cache, hsa_cache_info_t attribute, void *value) {
  (void)cache;
  if (attribute == HSA_CACHE_INFO_LEVEL) {
    *(uint8_t *)value = 2;
    return HSA_STATUS_SUCCESS;
  }
  if (attribute == HSA_CACHE_INFO_SIZE) {
    *(uint32_t *)value = 131072;
    return HSA_STATUS_SUCCESS;
  }
  return HSA_STATUS_ERROR_INVALID_ARGUMENT;
}

static void rocr_cache_name(uint64_t fixture, void *value) {
  static const char raw[] = {(char)0xff, (char)0xfe, 0};
  static const char long_raw[] = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
  if (fixture == 5) {
    /* The array declared by the header is larger than eight bytes. */
    memcpy(value, long_raw, sizeof(long_raw));
  } else if (fixture == 1) {
    *(const char **)value = NULL;
  } else if (fixture == 4) {
    /* Simulate a malformed provider's raw pointer bytes, without a C pointer
     * cast. */
    uintptr_t invalid_address = 1;
    memcpy(value, &invalid_address, sizeof(invalid_address));
  } else {
    *(const char **)value = fixture == 6 ? long_raw : raw;
  }
}

static hsa_status_t rocr_cache_info(hsa_cache_t cache,
                                    hsa_cache_info_t attribute, void *value) {
  uint64_t fixture = cache.handle - 456;
  if (attribute == HSA_CACHE_INFO_LEVEL) {
    *(uint8_t *)value = 1;
  } else if (attribute == HSA_CACHE_INFO_SIZE) {
    *(uint32_t *)value = 32;
  } else if (attribute == HSA_CACHE_INFO_NAME_LENGTH) {
    if (fixture != 3) {
      *(uint32_t *)value = 2;
      if (fixture == 2) {
        *(uint32_t *)value = 3;
      } else if (fixture == 5 || fixture == 6) {
        *(uint32_t *)value = 40;
      }
    }
  } else if (attribute == HSA_CACHE_INFO_NAME) {
    rocr_cache_name(fixture, value);
  } else {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  return HSA_STATUS_SUCCESS;
}

static void check_pci_parse(void) {
  MaxCacheCapture parsed = {0};
  assert(mojo_cache_parse_pci("0001:41:1f.7", &parsed) == 0);
  assert(parsed.domain == 1 && parsed.bdf == 0x41ff);
  assert(mojo_cache_parse_pci("41:1f.7", &parsed) != 0);
  assert(mojo_cache_parse_pci("0001:41:20.0", &parsed) != 0);
  assert(mojo_cache_parse_pci("0001:41:1f.8", &parsed) != 0);
  assert(mojo_cache_parse_pci("0001:41:1f.7trailing", &parsed) != 0);
  assert(mojo_cache_parse_pci("100000001:41:1f.7", &parsed) != 0);
  assert(mojo_cache_parse_pci("0001:100000041:1f.7", &parsed) != 0);
  assert(mojo_cache_parse_pci("0001:41:10000001f.7", &parsed) != 0);
  assert(mojo_cache_parse_pci("0001:41:1f.100000007", &parsed) != 0);
  assert(mojo_cache_parse_pci("ffffffffffffffffffffffff:41:1f.7", &parsed) !=
         0);
}

static void check_owner_mapping(void) {
  MaxCacheCapture capture = {.domain = 1, .bdf = 0x41ff};
  hsa_agent_t agent = {.handle = 123};
  mojo_cache_match_pci(&capture, agent, 0, 0x41ff);
  assert(capture.matches == 0); /* Equal BDF across domains must not join. */
  mojo_cache_match_pci(&capture, agent, 1, 0x41fe);
  assert(capture.matches == 0);
  mojo_cache_match_pci(&capture, agent, 1, 0x41ff);
  assert(capture.matches == 1 && capture.selected.handle == 123);
  mojo_cache_match_pci(&capture, agent, 1, 0x41ff);
  assert(capture.matches == 2); /* Same PCI partitions remain ambiguous. */
}

static void check_non_gpu_agents(void) {
  for (uint64_t fixture = 0; fixture < 3; ++fixture) {
    hsa_agent_t agent = {.handle = fixture};
    MaxCacheCapture skipped = {
        .agent_info = non_gpu_agent_kind,
        .failure_status = -1,
    };
    assert(mojo_cache_agent(agent, &skipped) == HSA_STATUS_SUCCESS);
    assert(!skipped.query_failed && skipped.matches == 0);
    assert(skipped.failure_stage == NULL && skipped.failure_status == -1);
    MaxCacheCapture preserved = {
        .agent_info = non_gpu_agent_kind,
        .selected = {.handle = 99},
        .matches = 1,
        .failure_status = -1,
    };
    assert(mojo_cache_agent(agent, &preserved) == HSA_STATUS_SUCCESS);
    assert(!preserved.query_failed && preserved.matches == 1);
    assert(preserved.selected.handle == 99 && preserved.failure_stage == NULL);
    assert(preserved.failure_status == -1);
  }
}

static void check_query_failure(void) {
  hsa_agent_t agent = {.handle = 123};
  assert(kamerton_mojo_max_cache_word(0, 0, 0) == -1);
  MaxCacheCapture failed = {
      .agent_info = failed_agent_info,
      .failure_status = -1,
  };
  assert(mojo_cache_agent(agent, &failed) == HSA_STATUS_SUCCESS);
  assert(failed.query_failed &&
         !strcmp(failed.failure_stage, "hsa_agent_device_query"));
  assert(failed.failure_status == HSA_STATUS_ERROR_INVALID_ARGUMENT);
  mojo_cache_fail(&failed, "later_failure_must_not_replace_first", 0);
  assert(!strcmp(failed.failure_stage, "hsa_agent_device_query"));
  for (uint64_t fixture = 0; fixture < 3; ++fixture) {
    agent.handle = 123 + fixture;
    MaxCacheCapture invalid = {
        .agent_info = invalid_agent_kind,
        .failure_status = -1,
    };
    assert(mojo_cache_agent(agent, &invalid) == HSA_STATUS_SUCCESS);
    assert(invalid.query_failed && invalid.matches == 0);
    assert(!strcmp(invalid.failure_stage,
                   "hsa_agent_device_type_unwritten_or_invalid"));
    assert(invalid.failure_status ==
           -1); /* Internal refusal, not API status. */
  }
}

static void check_borrowed_name_success(const MaxCacheCapture *pointer) {
  assert(pointer->records[0].name_status == HSA_STATUS_SUCCESS);
  assert(!pointer->query_failed);
  assert((uint8_t)pointer->records[0].name[0] == 0xff);
  assert((uint8_t)pointer->records[0].name[1] == 0xfe);
  assert(pointer->records[0].name[2] == 0);
}

static void check_borrowed_name_bound(const MaxCacheCapture *pointer) {
  assert(pointer->query_failed);
  assert(!strcmp(pointer->failure_stage, "hsa_cache_name_bound"));
  assert(pointer->failure_status == -1);
  assert(pointer->records[0].name_status == -1); /* NAME was never called. */
  assert(pointer->records[0].name[0] == 0);
}

static void check_borrowed_name_malformed(const MaxCacheCapture *pointer) {
  assert(pointer->records[0].name_status == HSA_STATUS_SUCCESS);
  assert(pointer->query_failed);
  assert(!strcmp(pointer->failure_stage, "rocr_cache_name_pointer_or_length"));
  assert(pointer->failure_status == -1);    /* Not an invented API error. */
  assert(pointer->records[0].name[0] == 0); /* Never pointer bytes as name. */
}

static void check_borrowed_name(uint64_t fixture) {
  hsa_cache_t cache = {.handle = 456 + fixture};
  MaxCacheCapture pointer = {
      .cache_info = rocr_cache_info,
      .failure_status = -1,
      .storage_byte_budget = max_cache_capture_bytes,
  };
  assert(mojo_cache_record(cache, &pointer) == HSA_STATUS_SUCCESS);
  assert(pointer.records[0].name_length_status == HSA_STATUS_SUCCESS);
  if (fixture == 0) {
    check_borrowed_name_success(&pointer);
  } else if (fixture == 6) {
    assert(!pointer.query_failed);
    assert(strlen(pointer.records[0].name) == 40);
    assert(!strcmp(pointer.records[0].name,
                   "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"));
  } else if (fixture == 3) {
    check_borrowed_name_bound(&pointer);
  } else {
    check_borrowed_name_malformed(&pointer);
  }
  free(pointer.records);
}

static void check_partial_and_borrowed_name(void) {
  MaxCacheCapture partial = {
      .cache_info = partial_cache_info,
      .failure_status = -1,
      .storage_byte_budget = max_cache_capture_bytes,
  };
  hsa_cache_t cache = {.handle = 456};
  assert(mojo_cache_record(cache, &partial) == HSA_STATUS_SUCCESS);
  assert(partial.query_failed && partial.count == 1);
  assert(partial.records[0].level == 2 && partial.records[0].size == 131072);
  assert(partial.records[0].name_length_status ==
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  assert(partial.records[0].name_status ==
         -1); /* No invented uncalled query status. */
  uint8_t name_bytes[8];
  assert(kamerton_mojo_max_cache_bytes(3, &partial, 0, name_bytes,
                                       sizeof(name_bytes)) == 0);
  for (uint64_t fixture = 0; fixture < 7; ++fixture) {
    check_borrowed_name(fixture);
  }
  free(partial.records);
}

static void check_growable_storage(void) {
  hsa_cache_t cache = {.handle = 456};
  MaxCacheCapture many = {
      .cache_info = rocr_cache_info,
      .failure_status = -1,
      .storage_byte_budget = 70 * sizeof(MaxCacheRecord),
  };
  for (uint32_t index = 0; index < 70; ++index) {
    assert(mojo_cache_record(cache, &many) == HSA_STATUS_SUCCESS);
    assert(!many.query_failed && many.count == index + 1);
  }
  assert(many.record_capacity * sizeof(MaxCacheRecord) <=
         many.storage_byte_budget);
  assert(mojo_cache_record(cache, &many) == HSA_STATUS_INFO_BREAK);
  assert(many.count == 70 && many.query_failed);
  assert(!strcmp(many.failure_stage, "hsa_cache_storage_byte_budget"));
  assert(many.failure_status == -1);
  for (uint32_t index = 0; index < many.count; ++index) {
    assert((uint8_t)many.records[index].name[0] == 0xff);
  }
  free(many.records);
  MaxCacheCapture tiny = {
      .cache_info = rocr_cache_info,
      .failure_status = -1,
      .storage_byte_budget = sizeof(MaxCacheRecord) - 1,
  };
  assert(mojo_cache_record(cache, &tiny) == HSA_STATUS_INFO_BREAK);
  assert(tiny.count == 0 && tiny.records == NULL && tiny.failure_status == -1);
  MaxCacheCapture zero = {.cache_info = rocr_cache_info, .failure_status = -1};
  assert(mojo_cache_record(cache, &zero) == HSA_STATUS_INFO_BREAK);
  assert(zero.count == 0 && zero.records == NULL);
  puts("PASS growable storage retains 70 stub records; byte-budget exhaustion "
       "is explicit");
}

static void check_word_projection(void) {
  MaxCacheRecord record = {
      .level = 2,
      .size = 131072,
      .level_status = HSA_STATUS_SUCCESS,
      .size_status = HSA_STATUS_ERROR_INVALID_ARGUMENT,
      .name_length_status = HSA_STATUS_SUCCESS,
      .name_status = -1,
  };
  MaxCacheCapture capture = {
      .domain = 3,
      .bdf = 0x41ff,
      .matches = 2,
      .count = 1,
      // hardware: runtime_query capture_selected_caches fixture answer
      .agent_cacheline = 64,
      .agent_cacheline_status = HSA_STATUS_SUCCESS,
      .observed_fields = 127,
      .failure_status = -1,
      .records = &record,
      .storage_byte_budget = max_cache_capture_bytes,
  };
  const int64_t expected[] = {
      3,
      0x41ff,
      2,
      1,
      2,
      131072,
      HSA_STATUS_SUCCESS,
      HSA_STATUS_ERROR_INVALID_ARGUMENT,
      64,
      HSA_STATUS_SUCCESS,
      127,
      -1,
      HSA_STATUS_SUCCESS,
      -1,
      max_cache_capture_bytes,
      sizeof(MaxCacheRecord),
  };
  const int record_fields[] = {
      0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0,
  };
  void *handle = &capture;
  for (uint32_t field = 0; field < 16; ++field) {
    assert(kamerton_mojo_max_cache_word(handle, field, 0) == expected[field]);
    assert(kamerton_mojo_max_cache_word(handle, field, UINT32_MAX) ==
           (record_fields[field] ? -1 : expected[field]));
  }
  assert(kamerton_mojo_max_cache_word(handle, 16, 0) == -1);
  assert(kamerton_mojo_max_cache_word(handle, UINT32_MAX, 0) == -1);
  puts("PASS all raw word fields, negative statuses, record index bounds and "
       "unknown field refusal (stub-only)");
}

/* Present decision: closed byte-field lookup preserves each wire ordinal and
 * refuses invalid fields/record indices/capacities, never fabricated bytes. */
static void check_byte_projection(void) {
  MaxCacheRecord record = {.name_status = HSA_STATUS_SUCCESS, .name = "cache"};
  MaxCacheCapture capture = {
      .count = 1,
      .pci = "0001:02:03.4",
      .hip_library = "/hip",
      .hsa_library = "/hsa",
      .failure_stage = "retained_failure",
      .records = &record,
  };
  const char *expected[] = {
      "0001:02:03.4", "/hip", "/hsa", "cache", "retained_failure",
  };
  uint8_t bytes[64];
  for (uint32_t field = 0; field < 5; ++field) {
    size_t count = strlen(expected[field]);
    assert(kamerton_mojo_max_cache_bytes(field, &capture, 0, bytes, count) ==
           (int64_t)count);
    assert(memcmp(bytes, expected[field], count) == 0);
    memset(bytes, 0xA5, sizeof(bytes));
    assert(kamerton_mojo_max_cache_bytes(field, &capture, 0, bytes,
                                         count - 1) == -1);
    assert(bytes[0] == 0xA5);
  }
  assert(kamerton_mojo_max_cache_bytes(3, &capture, 1, bytes, sizeof(bytes)) ==
         -1);
  assert(kamerton_mojo_max_cache_bytes(5, &capture, 0, bytes, sizeof(bytes)) ==
         -1);
  assert(kamerton_mojo_max_cache_bytes(UINT32_MAX, &capture, 0, bytes,
                                       sizeof(bytes)) == -1);
  assert(kamerton_mojo_max_cache_bytes(0, NULL, 0, bytes, sizeof(bytes)) == -1);
  capture.failure_stage = NULL;
  record.name_status = -1;
  assert(kamerton_mojo_max_cache_bytes(4, &capture, 0, bytes, 0) == 0);
  assert(kamerton_mojo_max_cache_bytes(3, &capture, 0, bytes, 0) == 0);
}

static int verify_memory_policy_repeat_noop(const char *name) {
  if (unsetenv(name) != 0 ||
      kamerton_mojo_max_gpu_apply_default_memory_policy() != 0 ||
      getenv(name) != NULL) {
    return 14;
  }
  if (setenv(name, "10", 1) != 0 ||
      kamerton_mojo_max_gpu_apply_default_memory_policy() != 0) {
    return 15;
  }
  const char *after = getenv(name);
  return (after != NULL && strcmp(after, "10") == 0) ? 0 : 16;
}

typedef struct {
  const char *preset;
  const char *expected_first;
  int verify_repeat_noop;
} MemoryPolicyProbeSpec;

static int run_memory_policy_child_body(const MemoryPolicyProbeSpec *spec) {
  const char *name = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT";
  if ((spec->preset != NULL ? setenv(name, spec->preset, 1) : unsetenv(name)) !=
          0 ||
      kamerton_mojo_max_gpu_apply_default_memory_policy() != 0) {
    return 10;
  }
  const char *applied = getenv(name);
  if (applied == NULL || strcmp(applied, spec->expected_first) != 0) {
    return 13;
  }
  return spec->verify_repeat_noop ? verify_memory_policy_repeat_noop(name) : 0;
}

static void run_memory_policy_child_probe(const MemoryPolicyProbeSpec *spec) {
  fflush(stdout);
  pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    _exit(run_memory_policy_child_body(spec));
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_default_memory_policy(void) {
  /* Child 1: unset before first call -> defaults to "0"; repeats are no-ops. */
  const MemoryPolicyProbeSpec default_spec = {NULL, "0", 1};
  run_memory_policy_child_probe(&default_spec);
  /* Child 2: caller-preset before first call -> preserved by overwrite=0. */
  const MemoryPolicyProbeSpec preset_spec = {"10", "10", 0};
  run_memory_policy_child_probe(&preset_spec);
}

int main(void) {
  check_pci_parse();
  check_owner_mapping();
  check_non_gpu_agents();
  check_query_failure();
  check_partial_and_borrowed_name();
  check_growable_storage();
  check_word_projection();
  check_byte_projection();
  check_default_memory_policy();
  puts("PASS full-PCI parse, domain separation, partition ambiguity, null "
       "handle");
  puts("PASS first-failure stage/status and retained partial cache facts "
       "(stub-only)");
  puts("PASS unwritten/invalid device kind and unwritten name length refuse "
       "without fabricated observations (stub-only)");
  return 0;
}
