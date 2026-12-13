{"title":"Saved tuning and replay","summary":"Separate tuning from replay and bind correctness checks to the same settings as timing."}
---
# Saved tuning and replay

JAX and Reactant saved-choice routes distinguish tuning from replay. Both correctness and
timed runs must use the same frozen choices and numerical settings.

```sh
export KAMERTON_TUNING_STORE=/absolute/private/cache
export KAMERTON_TUNING_PHASE=tuning
# Fill: run the route's prepared correctness plan once, untimed, in its own state root.
export KAMERTON_TUNING_PHASE=replay
# Check and time that same selected route with frozen choices.
```

These assignments do not run a benchmark. The selected route's actual launch, tool and
device requirements still apply. Replay does not silently fall back to retuning when an
authenticated choice/context is absent, invalid or incompatible, so a cold store needs the
fill first. The harness admits `tuning` for JAX and Reactant graphics routes only on an
untimed launch. After that run it writes `tuning-fill.json` (the saved-choice manifest
before and after) beside the run's runtime recheck and refuses the run with
`BENCH_TUNING_FILL`: a tuning launch is never a checked or timed result, even when it tuned
nothing new. A timed launch, or an untimed one naming no phase, is refused before it starts.
JAX also requires the store directory itself to be owner-only writable; a group- or
other-writable store is refused under replay and left uncached (one stderr line) under tuning.

The store is a machine setting, never part of a route declaration. The harness passes its own
store and phase only to routes that declare tuning roots, creates each declared root before the
first fingerprint, and records both values with the run. When a route does not read the phase
(Python Triton GPU via its untimed `KAMERTON_TRITON_TILE_TUNING=1` fill switch), an untimed fill
populates its declared root and later timed runs replay those saved choices unchanged.

## Same computation

The harness binds thread environment, launch controls, reported thread counts and saved-choice
file inventories. CPU-set differences, changed choices or undeclared choice stores cannot be
hidden by calling both runs the same engine. Executable caches and observation logs are not
the saved-choice inventory.

Complete publication proof additionally needs actual per-child affinity/thread observations
and authenticated route qualification. A stored hash or host-only test does not manufacture
GPU replay evidence. See [publication gaps](results.html).
