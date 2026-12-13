{"title":"How engines reach the hardware","summary":"Every declared execution route generated from repository settings, mapping each engine through its lineage track, backend, provider, target, and device."}
---
# How engines reach the hardware

Kamerton declares **{{fact:declared_route_count}}** execution routes across
**{{fact:engine_count}}** registered engines in **{{fact:family_count}}** language families:
**{{fact:declared_routes_both}}** engines declare both CPU and GPU routes,
**{{fact:declared_routes_gpu_only}}** declare GPU routes only, and
**{{fact:declared_routes_cpu_only}}** declare CPU routes only. By named benchmark routes
(`benchmarks/route-names.json`), there are **{{fact:route_count}}** routes
(**{{fact:kp.routes.both}}** engines with both CPU and GPU benchmark routes,
**{{fact:kp.routes.gpu_only}}** GPU only, and **{{fact:kp.routes.cpu_only}}** CPU only), alongside
**{{fact:forward_plan_count}}** registered forward-session timing plans.

## Four execution layers

Every engine reaches hardware through one of four implementation tracks recorded in
`tools/docs-site/data/engine-lineage.json`:

- **Educational scalar references:** single-threaded CPU loops implementing `GRAPH-001`,
  `NUMERICS-001`, and `OPT-STATE-001` line by line without vectorization or compiler fusion.
- **Hand-optimized native CPU engines:** register- or output-tiled SIMD matrix products, vectorized
  BF16 and 8-bit codecs, and resident prediction storage targeting x86-64 CPUs.
- **Compiler and framework runtimes:** array frameworks and graph compilers (XLA, Reactant, IREE,
  Modular MAX, Burn) lowering project-defined operations onto CPU or AMD ROCm GPU targets.
- **Direct GPU kernel engines:** explicit device kernels and vendor matrix-product libraries
  (ROCm HIP with `hipBLASLt`, Kokkos, Triton, CubeCL) authored directly for AMD GPUs.

Declaring a route states how an engine can be invoked on a host or device; it is never proof that
every scenario or timing check has passed on that hardware.

## Declared route map

Generated directly from `spec/engines.json`, `spec/*-package-layout.json`,
`benchmarks/route-names.json`, `benchmarks/benchmark-definition.json`, and
`tools/docs-site/data/engine-lineage.json`:

{{fact:engine_route_map_table}}

## Related pages

- [Route and evidence explorer](lab-inventory.html) lets you filter declared routes interactively.
- [Choose an engine](engines.html) groups engines by lineage with code locations and benchmark
  profiles.
- [How the engine code is organised](engine-structure.html) shows the shared `ARCH-001` concern
  areas and core operators.
- [What is verified, and known limits](limitations.html) states per-scenario verification status and
  device restrictions.
- [Saved tuning and replay](replay.html) explains how autotuned GPU routes separate tuning from
  checked and timed replay.
