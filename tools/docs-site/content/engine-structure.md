{"title":"How the engine code is organized","summary":"The shared architecture blueprint across every language family: concern areas, allowed dependencies, core operators, and registered engine code roots."}
---
# How the engine code is organized

Every language family in Kamerton follows one shared architecture contract
(`spec/decisions/ARCH-001.json`): **{{fact:arch.facade_count}}** concern areas (`facades`),
**{{fact:arch.operation_count}}** public operations, **{{fact:arch.operator_count}}** core
operators, and **{{fact:arch.structure_count}}** shared data structures across all
**{{fact:family_count}}** language families and **{{fact:engine_count}}** registered engines.

## Boundary rules

- **Acyclic concern graph:** dependencies flow strictly downward according to the declared table
  below; cycles between concern areas are refused.
- **Engine and optimizer isolation:** `engine` and `optimizer` never import each other. The
  `runner` concern area connects them when executing training requests.
- **Same-mechanism family sharing and core isolation:** within one language family, code that would
  otherwise be duplicated across engines—including same-mechanism numerical evaluation code—lives
  once in an enumerated shared family module and counts as one implementation with one evidence
  vote. Each engine keeps its own implementation only where its numerical mechanism differs
  (scalar, SIMD, or device). Engines never import another engine directly, and the canonical
  reference never hosts shared numerical code (sharing only backend-free protocol and format leaves
  explicitly designated in the Python family layout).
- **Machine-checked boundaries:** `tools/quality/src/kamerton_quality/architecture_edges/`
  (registered in `spec/checker-registry.json`) checks module imports and C++ production `#include`
  edges across every language family against these rules.

## The {{fact:arch.facade_count}} concern areas

Generated directly from `spec/decisions/ARCH-001.json`:

{{fact:arch.facade_table}}

## The {{fact:arch.operator_count}} core operators

Generated directly from `spec/decisions/ARCH-001.json`:

{{fact:arch.operator_table}}

## Registered engine code roots

Generated directly from `spec/engines.json`, `spec/*-package-layout.json`, and
`tools/docs-site/data/engine-lineage.json`:

{{fact:engine_code_table}}

## Related pages

- [Choose an engine](engines.html) groups engines by implementation lineage and benchmark plans.
- [How engines reach the hardware](route-map.html) maps every declared execution route to its
  backend, provider, target, and device.
- [How to read this project](how-to-read-this-project.html) explains educational versus optimized
  engines and full-word cross-language names (`VOCAB-001`).
- [Decisions (`ARCH-001`)](decisions.html#arch-001) summarizes the architecture decision file.
