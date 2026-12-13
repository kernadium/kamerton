"""Every route resolves one method; prepared plans retain the resolved settings."""

import copy
import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session.settings import (
    MEASUREMENT_SETTINGS_PATH,
    load_session_settings,
)
from kamerton_benchmark.forward_session.time_budget import is_time_budget
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_parameters import (
    authenticated_meas,
    validate_measurement_parameters,
    validate_selected_measurement_parameters,
)
from kamerton_benchmark.models import load_plan
from meas_policy_test_support import install_synthetic_meas_policy

from ..preparation.preparation_support import synthetic_custody
from ..test_plan_settings import _change_warm_minimum

_ROOT = Path(__file__).resolve().parents[5]
_ROUTE_COUNT = 19
_SETTINGS = sorted((_ROOT / "benchmarks/plans").glob("*-forward-session.json"))
_PREPARED = [
    _ROOT / "benchmarks/plans/dotnet-educational-forward-session.json",
    _ROOT / "benchmarks/plans/rust-optimized-portable-forward-session.json",
]


def _synthetic_policy_checkout(tmp_path: Path, path: Path) -> Path:
    root = tmp_path / "policy-checkout"
    for rel in (
        Path("spec/decisions/SCEN-001.json"),
        Path(MEASUREMENT_SETTINGS_PATH),
        path.relative_to(_ROOT),
    ):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / rel, dest)
    (root / "spec/decisions").mkdir(parents=True, exist_ok=True)
    install_synthetic_meas_policy(root)
    return root


def _machine_bound(tmp_path: Path, path: Path) -> tuple[JsonObject, JsonObject]:
    """The plan's parameters with the machine fields plan preparation fills in, and MEAS-001."""
    root = _synthetic_policy_checkout(tmp_path, path)
    settings = load_session_settings(root, path.relative_to(_ROOT))
    parameters = copy.deepcopy(
        require_object(settings.document["measurement_parameters"], "parameters")
    )
    parameters["lock_identity"] = "/synthetic/shared.lock"
    require_object(parameters["fitness"], "fitness")["power_profile"] = "performance"
    policy = authenticated_meas(
        root, require_object(settings.document["decision_digests"], "digests")
    )
    return parameters, policy


@pytest.mark.parametrize(
    "path",
    _SETTINGS,
    ids=[
        "cpp-hip",
        "cpp-kokkos",
        "dotnet-educational",
        "dotnet-optimized",
        "julia-cpu",
        "julia-gpu",
        "julia-reactant-cpu",
        "mojo-cpu",
        "mojo-max",
        "python-iree-cpu",
        "python-iree-gpu",
        "python-jax-cpu",
        "python-jax-gpu",
        "python-triton-gpu",
        "rust-burn-cpu",
        "rust-burn-rocm",
        "rust-cubecl-hip",
        "rust-educational",
        "rust-optimized-portable",
    ],
)
def test_should_admit_every_route_when_shared_forward_settings_are_resolved(
    tmp_path: Path, path: Path
) -> None:
    # Given: A committed forward plan, machine-bound against a complete synthetic MEAS-001 policy.
    parameters, policy = _machine_bound(tmp_path, path)
    # When: Both the plan schema and the MEAS-001 selection check run.
    validate_measurement_parameters(parameters)
    validate_selected_measurement_parameters(parameters, policy)
    # Then: Every route selects the same shared method, labelled in its stated change.
    assert is_time_budget(parameters)
    change = require_object(
        require_object(parameters["session_time_budget"], "budget")["change"], "change"
    )
    assert "Shared forward time-budget sampling" in str(change["description"])


@pytest.mark.parametrize("path", _PREPARED, ids=["dotnet-educational", "rust-optimized-portable"])
def test_should_prepare_and_load_committed_sampling_when_its_policy_must_not_be_reinterpreted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: Real committed settings and labelled synthetic build/workload/machine custody only.
    fake, settings, arguments = synthetic_custody(tmp_path, monkeypatch, path)
    # When: The real public command prepares, loads and emits the actual closed envelope.
    assert main(arguments) == 0
    envelope = parse_json_bytes(capsys.readouterr().out.encode(), "actual preparation envelope")
    declared = require_object(settings.document["measurement_parameters"], "settings")
    _assert_preparation_envelope(envelope)
    report = require_object(envelope["data"], "prepared data")
    for name in ("plan", "correctness_plan"):
        prepared = fake.root / str(require_object(report[name], name)["path"])
        loaded = load_plan(fake.root, prepared)
        actual = require_object(loaded.measurement_parameters, "parameters")
        assert actual["sampling"] == declared["sampling"]
        assert actual["session_time_budget"] == declared["session_time_budget"]
        assert is_time_budget(actual) == is_time_budget(declared)
    binding_record = load_json(
        fake.root / str(require_object(report["binding"], "binding")["path"]), "prepared binding"
    )
    assert binding_record["measurement_settings"] == settings.measurement_settings
    assert binding_record["decision_digests"] == settings.document["decision_digests"]
    _assert_retained_plan_policy(fake.root, prepared, declared)
    # Then: Malformed sampling fields still fail public plan loading.
    malformed = load_json(prepared, "prepared plan")
    parameters = require_object(malformed["measurement_parameters"], "parameters")
    require_object(parameters["sampling"], "sampling")["warmup_max"] = 20
    invalid = fake.root / "invalid-policy.json"
    invalid.write_bytes(canonical_json_bytes(malformed))
    with pytest.raises(BenchmarkError):
        load_plan(fake.root, invalid)


def _assert_retained_plan_policy(root: Path, prepared: Path, declared: JsonObject) -> None:
    """Keep current-policy drift refusal separate from replay under the retained bytes."""
    policy_path = root / "spec/decisions/MEAS-001.json"
    original_policy = policy_path.read_bytes()
    _change_warm_minimum(root)
    with pytest.raises(BenchmarkError) as caught:
        load_plan(root, prepared)
    assert caught.value.code == "BENCH_DECISION_DRIFT"
    # Replay uses the retained decision bytes rather than overriding them.
    policy_path.write_bytes(original_policy)
    retained = load_plan(root, prepared)
    assert (
        require_object(retained.measurement_parameters, "retained")["session_time_budget"]
        == (declared["session_time_budget"])
    )


def _assert_preparation_envelope(envelope: JsonObject) -> None:
    """Validate actual public output, refusing crossed policies and unknown result members."""
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    assert envelope["command"] == "prepare-session-plan" and envelope["status"] == "success"
    crossed: JsonObject = {"unknown_counts": [16, 32], "unknown_total_limit": 4096}
    for mutation in (
        crossed,
        {"unknown": True},
        {"policy": "other"},
        {"procedure_status": "approved"},
    ):
        malformed = copy.deepcopy(envelope)
        require_object(malformed["data"], "data").update(mutation)
        with pytest.raises(BenchmarkError, match=r"command-envelope\.schema\.json"):
            validate_public_document(_ROOT, "command-envelope.schema.json", malformed)


def test_should_list_one_settings_file_per_reviewed_route_when_plan_files_are_checked() -> None:
    # Given: All reviewed forward-session route settings files.
    names = [path.stem for path in _SETTINGS]
    # When: The Rust optimized forward-session plan files are collected by prefix.
    variants = {name for name in names if name.startswith("rust-optimized")}
    # Then: Every reviewed route has one file, and Rust optimized declares its single route.
    assert len(names) == _ROUTE_COUNT
    assert variants == {"rust-optimized-portable-forward-session"}


@pytest.mark.parametrize(
    ("group", "name", "value"),
    [
        pytest.param("session_time_budget", "warm_minimum_ns", 1, id="warm-minimum"),
        pytest.param("session_time_budget", "warm_maximum_ns", 40000000000, id="warm-maximum"),
        pytest.param("session_time_budget", "warm_round_target_ns", 400000000, id="warm-round"),
        pytest.param("session_time_budget", "min_warm_rounds", 3, id="min-warm-rounds"),
        pytest.param("session_time_budget", "warm_time_cap_seconds", 300, id="warm-time-cap"),
        pytest.param("session_time_budget", "target_duration_ns", 900000000, id="target"),
        pytest.param("session_time_budget", "slowdown_ratio_max", "1.20", id="slowdown"),
        pytest.param(
            "session_time_budget", "scored_run_budget_seconds", 601, id="scored-run-limit"
        ),
        pytest.param(
            "session_time_budget", "load_compile_budget_seconds", 601, id="load-compile-limit"
        ),
        pytest.param("session_time_budget", "evidence_byte_limit", 134217729, id="byte-limit"),
        pytest.param("session_time_budget", "evidence_file_limit", 4097, id="file-limit"),
        pytest.param("sampling", "stable_ratio_max", "1.20", id="ratio"),
        pytest.param("sampling", "interval_count", 8, id="intervals"),
        pytest.param("precision", "maximum_ratio", "0.20", id="precision"),
        pytest.param("fitness", "mains_required", False, id="fitness"),
    ],
)
def test_should_refuse_a_forward_plan_when_any_selected_setting_changes(
    tmp_path: Path, group: str, name: str, value: JsonValue
) -> None:
    # Given: A forward plan with one authenticated selected setting changed.
    parameters, policy = _machine_bound(tmp_path, _SETTINGS[0])
    require_object(parameters[group], group)[name] = value
    # When: the plan is validated and checked against the MEAS-001 selection.
    # Then: plan validation or the narrow selection refuses it.
    with pytest.raises(BenchmarkError):
        validate_measurement_parameters(parameters)
        validate_selected_measurement_parameters(parameters, policy)


def test_should_refuse_a_plan_when_it_carries_an_unknown_sampling_policy(tmp_path: Path) -> None:
    # Given: A forward plan that also carries an unknown sampling policy member.
    parameters, _policy = _machine_bound(tmp_path, _SETTINGS[0])
    parameters["unknown_sampling"] = {}
    # When: the plan is validated.
    # Then: a plan names exactly one sampling policy.
    with pytest.raises(BenchmarkError):
        validate_measurement_parameters(parameters)


def test_should_refuse_bound_policy_when_selected_time_budget_or_schedule_is_missing(
    tmp_path: Path,
) -> None:
    # Given: A bound policy document missing selected_time_budget or required sampling fields.
    parameters, policy = _machine_bound(tmp_path, _SETTINGS[0])
    missing_budget = copy.deepcopy(policy)
    require_object(missing_budget["ordinary_forward_session_completed_work"], "session").pop(
        "selected_time_budget"
    )
    missing_schedule = copy.deepcopy(policy)
    require_object(
        require_object(missing_schedule["ordinary_forward_session_completed_work"], "session")[
            "selected_sampling"
        ],
        "sampling",
    ).pop("starts_per_point")
    # When: policy validation runs on either incomplete policy.
    # Then: validation fails closed with BENCH_MEAS_SELECTION.
    with pytest.raises(BenchmarkError) as caught_budget:
        validate_selected_measurement_parameters(parameters, missing_budget)
    assert caught_budget.value.code == "BENCH_MEAS_SELECTION"
    with pytest.raises(BenchmarkError) as caught_schedule:
        validate_selected_measurement_parameters(parameters, missing_schedule)
    assert caught_schedule.value.code == "BENCH_MEAS_SELECTION"
