/* Immutable build input byte transport only. Mojo validates and hashes every
 * consumed byte. */
#include <stdint.h>
#include <string.h>

#ifndef KAMERTON_BUILD_METADATA
#error "The build must name its verified consumed-source metadata"
#endif
#ifndef KAMERTON_FORMATTER_LOCK
#error "The build must name its consumed formatter lock"
#endif
#ifndef KAMERTON_ENGINE_CATALOG
#error "The build must name its exact engine catalog"
#endif

#define EMBED(symbol, path)                                                    \
  __asm__(".pushsection .rodata\n.balign 1\n"                                  \
          ".global " #symbol "_start\n.hidden " #symbol "_start\n" #symbol     \
          "_start:\n.incbin \"" path "\"\n"                                    \
          ".global " #symbol "_end\n.hidden " #symbol "_end\n" #symbol         \
          "_end:\n.popsection\n");                                             \
  extern const uint8_t symbol##_start[], symbol##_end[]

EMBED(mojo_build_metadata, KAMERTON_BUILD_METADATA);
EMBED(mojo_formatter_lock, KAMERTON_FORMATTER_LOCK);
EMBED(mojo_engine_catalog, KAMERTON_ENGINE_CATALOG);
#ifdef KAMERTON_MAX_COMPILED_ROUTE_EVIDENCE
EMBED(mojo_max_compiled_route_evidence, KAMERTON_MAX_COMPILED_ROUTE_EVIDENCE);
#define MAX_COMPILED_EVIDENCE_ROW ROW(mojo_max_compiled_route_evidence)
#else
/* A genuine optional observation artifact. Absence never means non-use. */
#define MAX_COMPILED_EVIDENCE_ROW {0, 0}
#endif

#define ROW(symbol) {symbol##_start, symbol##_end}
typedef struct {
  const uint8_t *start, *end;
} BuildInputSpan;

static const BuildInputSpan *embedded_input(uint32_t index) {
  /* Linker-owned immutable addresses; initialize their table in its accessor,
   * not through an apparent C global-data initialization dependency. */
  static const BuildInputSpan inputs[] = {
      ROW(mojo_build_metadata),
      ROW(mojo_formatter_lock),
      ROW(mojo_engine_catalog),
      MAX_COMPILED_EVIDENCE_ROW,
  };
  if (index >= sizeof(inputs) / sizeof(inputs[0])) {
    return NULL;
  }
  return &inputs[index];
}
extern int64_t kamerton_mojo_build_input_size(uint32_t index) {
  const BuildInputSpan *input = embedded_input(index);
  if (!input) {
    return -1;
  }
  return (int64_t)((uintptr_t)input->end - (uintptr_t)input->start);
}

extern int64_t kamerton_mojo_build_input_copy(uint32_t index, uint8_t *bytes,
                                              uint64_t capacity) {
  int64_t count = kamerton_mojo_build_input_size(index);
  if (count < 0 || (uint64_t)count > capacity) {
    return -1;
  }
  if (count) {
    memcpy(bytes, embedded_input(index)->start, (size_t)count);
  }
  return count;
}
