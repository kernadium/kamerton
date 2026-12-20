"""Current criterion descriptions and explicit missing-evidence classification."""

CRITERIA: tuple[tuple[int, str, str, bool], ...] = (
    (
        1,
        "BENCH_DECISION_DRIFT",
        "Digests identify current public decision bytes; publication authority is not asserted.",
        False,
    ),
    (
        2,
        "BENCH_PUBLICATION_NOT_ACTIVATED",
        "Current measurement rules retain internal, publishable=false reports; no "
        "publication successor is selected.",
        False,
    ),
    (
        3,
        "BENCH_REPORT_REPLAY",
        "Complete inventory, strict documents, raw-to-report projection and "
        "retained sample evidence replayed byte-exact.",
        False,
    ),
    (
        4,
        "BENCH_NOT_MEASUREMENT_REPORT",
        "Only the current closed ordinary measurement report is a candidate, "
        "never an orchestration or tuning report.",
        False,
    ),
    (
        5,
        "BENCH_PUBLIC_FIELDS_INCOMPLETE",
        "The complete public measurement/energy/roof field selection is not yet activated.",
        True,
    ),
    (
        6,
        "BENCH_WORKLOAD_UNQUALIFIED",
        "Graph-only evidence does not qualify whole training or inference.",
        False,
    ),
    (
        7,
        "BENCH_CHILD_AFFINITY_UNOBSERVED",
        "Checked settings and saved choices are bound; ordinary replay checks each "
        "actual child PID CPU set and engine-reported thread count against the binding.",
        True,
    ),
    (
        8,
        "BENCH_SAMPLING_UNAVAILABLE",
        "Existing verifier replays selected counts, every pair/sample, order and "
        "descriptive statistics; no subset or favorable retake is selected.",
        False,
    ),
    (
        9,
        "BENCH_FITNESS_UNQUALIFIED",
        "Fitness complaints remain in-band; unavailable or unqualified telemetry "
        "earns no publication credit.",
        False,
    ),
    (
        10,
        "BENCH_LOCK_UNAVAILABLE",
        "Existing replay checks the same lock identity, ordinary launch "
        "completion and descendant cleanup at retained boundaries.",
        False,
    ),
    (
        11,
        "BENCH_EVIDENCE_UNAVAILABLE",
        "Inventory digest closure and retention-mode restrictions passed ordinary "
        "replay; records-only is not raw-state replay.",
        False,
    ),
    (
        12,
        "BENCH_PHASE_UNAVAILABLE",
        "Ordinary replay checks the selected separate training/inference "
        "computation basis and input sequence.",
        False,
    ),
    (
        13,
        "BENCH_REPEATABILITY_UNAVAILABLE",
        "Exactly the retained independent executions, not a global rescue.",
        True,
    ),
    (
        14,
        "BENCH_POINT_OBSERVERS_UNQUALIFIED",
        "Required energy and untimed peak-memory observations are not fully "
        "selected and qualified.",
        True,
    ),
    (
        15,
        "BENCH_LIVE_ROUTE_CONTROL_UNAVAILABLE",
        "The storage checker is available; an authenticated live engine producer "
        "and real planted control are still required.",
        True,
    ),
    (
        16,
        "BENCH_CENSUS_UNAVAILABLE",
        "A complete current canonical-judge census covering every dependent graph "
        "and optimizer comparison is required.",
        True,
    ),
    (
        17,
        "BENCH_BENCHMARK_CONFORMANCE_UNAVAILABLE",
        "The benchmark-size scenario and retained answer production/storage "
        "require selection before route qualification.",
        True,
    ),
    (
        18,
        "BENCH_TUNING_COMPLETION_UNAVAILABLE",
        "Without an authenticated completed-tuning record this route is correct, "
        "not timed for publication.",
        True,
    ),
    (
        19,
        "BENCH_SCENARIO_GRID_NOT_SELECTED",
        "A selected publication scenario grid and required preceding three-block "
        "conformance are absent.",
        False,
    ),
    (
        20,
        "BENCH_DISCLOSURES_UNAVAILABLE",
        "Diagnostic intercept/spread retained; missing complete overhead and "
        "hardware-limit observations are explicitly not measured, never zero or "
        "an eligibility gate.",
        False,
    ),
)

# PUB-09 when the run used --standalone-cpu-build: an explicit non-publishable build mode.
STANDALONE_CPU_BUILD_NONPUBLISHABLE = "BENCH_STANDALONE_CPU_BUILD"
STANDALONE_CPU_BUILD_NONPUBLISHABLE_DETAIL = (
    "Run used --standalone-cpu-build; standalone CPU results are never publishable."
)

# PUB-13 when repeats were compared and differ: an observed failure, not missing evidence.
REPEATABILITY_MISMATCHED = "BENCH_REPEATABILITY_MISMATCHED"
REPEATABILITY_MISMATCHED_DETAIL = (
    "Independent executions of the same work were compared and their bound output digests differ."
)
