"""Portable settings admission is independent of plan creation and machine observation."""

import json
import shutil
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.parameters import SESSION_ROUTES
from kamerton_benchmark.forward_session.settings import (
    MEASUREMENT_SETTINGS_PATH,
    load_session_settings,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
)
from meas_policy_test_support import (
    install_synthetic_meas_policy,
    load_synthetic_session_settings,
)

_ROOT = Path(__file__).resolve().parents[4]
_SETTINGS = sorted((_ROOT / "benchmarks/plans").glob("*-forward-session.json"))
_OPTIMIZED = Path("benchmarks/plans/dotnet-optimized-forward-session.json")


def _settings_copy() -> JsonObject:
    return deepcopy(load_synthetic_session_settings(_OPTIMIZED).document)


def _write(root: Path, document: JsonObject) -> Path:
    document = deepcopy(document)
    shared = load_json(_ROOT / MEASUREMENT_SETTINGS_PATH, "shared measurement settings")
    document.pop("measurement_parameters", None)
    document.pop("decision_digests", None)
    decisions = root / "spec/decisions"
    decisions.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_ROOT / "spec/decisions/SCEN-001.json", decisions / "SCEN-001.json")
    install_synthetic_meas_policy(root)
    shared_path = root / MEASUREMENT_SETTINGS_PATH
    shared_path.parent.mkdir(parents=True, exist_ok=True)
    shared_path.write_text(json.dumps(shared))
    path = root / "benchmarks/plans/settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))
    return path


def _change_warm_minimum(root: Path) -> None:
    """Change just the selected operational minimum in a disposable policy fixture."""
    path = root / "spec/decisions/MEAS-001.json"
    decision = load_json(path, "MEAS decision")
    policy = require_object(decision["normative_value"], "policy")
    session = require_object(policy["ordinary_forward_session_completed_work"], "session")
    budget = require_object(session["selected_time_budget"], "budget")
    minimum = int(str(budget["warm_minimum_ns"]))
    budget["warm_minimum_ns"] = minimum - 1 if minimum > 1 else minimum + 1
    path.write_bytes(canonical_json_bytes(decision))


@pytest.mark.parametrize(
    "path",
    [pytest.param(path, id=path.stem) for path in _SETTINGS],
    ids=[
        "cpp-hip-forward-session",
        "cpp-kokkos-forward-session",
        "dotnet-educational-forward-session",
        "dotnet-optimized-forward-session",
        "julia-cpu-forward-session",
        "julia-gpu-forward-session",
        "julia-reactant-cpu-forward-session",
        "mojo-cpu-forward-session",
        "mojo-max-forward-session",
        "python-iree-cpu-forward-session",
        "python-iree-gpu-forward-session",
        "python-jax-cpu-forward-session",
        "python-jax-gpu-forward-session",
        "python-triton-gpu-forward-session",
        "rust-burn-cpu-forward-session",
        "rust-burn-rocm-forward-session",
        "rust-cubecl-hip-forward-session",
        "rust-educational-forward-session",
        "rust-optimized-portable-forward-session",
    ],
)
def test_should_load_reviewed_session_settings_when_a_committed_file_is_read(path: Path) -> None:
    # Given: one committed settings file under its plain engine name.
    # When: the preparation owner validates it.
    settings = load_synthetic_session_settings(path)
    # Then: it names a reviewed route, carries no machine observation and keeps its own plan name.
    route = (settings.engine_id, settings.execution["configuration_id"])
    assert route in SESSION_ROUTES
    assert settings.plan_id == path.stem
    parameters = require_object(settings.document["measurement_parameters"], "parameters")
    assert "lock_identity" not in parameters
    assert "power_profile" not in require_object(parameters["fitness"], "fitness")


def test_should_cover_every_session_route_when_the_committed_settings_are_listed() -> None:
    # Given: every committed settings file.
    # When: their routes are collected.
    routes = {
        (settings.engine_id, settings.execution["configuration_id"])
        for settings in (load_synthetic_session_settings(path) for path in _SETTINGS)
    }
    # Then: each reviewed session route has exactly one committed plan source.
    assert routes == SESSION_ROUTES
    identities = {
        json.dumps(load_synthetic_session_settings(path).execution, sort_keys=True)
        for path in _SETTINGS
    }
    assert len(_SETTINGS) == len(identities)


def test_should_bind_one_plan_per_provider_when_loading_julia_settings() -> None:
    # Given: the registered forward settings for every engine.
    # When: select Julia plans by provider and device.
    actual = {
        (settings.plan_id, settings.execution["provider_id"], settings.execution["device_id"])
        for settings in (load_synthetic_session_settings(path) for path in _SETTINGS)
        if settings.engine_id == "julia"
    }
    # Then: all three providers have distinct plans.
    assert actual == {
        ("julia-cpu-forward-session", "julia_project_owned_blas", "cpu"),
        ("julia-reactant-cpu-forward-session", "reactant_project_owned_cpu_optimizer", "cpu"),
        ("julia-gpu-forward-session", "reactant_project_owned_optimizer", "gfx1151"),
    }


@pytest.mark.parametrize(
    "changed",
    (
        {"engine_id": "unknown_julia_engine"},
        {"backend_id": "unknown_backend_a", "provider_id": "unknown_provider_a"},
        {"device_id": "cpu"},
        {"configuration_id": "case1a_bf16"},
    ),
    ids=(
        "unregistered-engine-id",
        "unregistered-backend-provider",
        "wrong-device",
        "wrong-configuration",
    ),
)
def test_should_refuse_the_forward_plan_when_the_julia_route_or_engine_id_is_unregistered(
    tmp_path: Path, changed: dict[str, str]
) -> None:
    # Given: a registered GPU plan with one changed route field.
    template = Path("benchmarks/plans/julia-gpu-forward-session.json")
    document = deepcopy(load_synthetic_session_settings(template).document)
    require_object(document["requested_execution"], "execution").update(changed)
    path = _write(tmp_path, document)
    # When: the settings reader validates the route.
    with pytest.raises(BenchmarkError) as error:
        load_session_settings(tmp_path, path)
    # Then: it refuses the route rather than failing schema validation.
    assert error.value.code == "BENCH_SESSION_ROUTE"


def test_should_change_every_route_when_only_the_meas_minimum_warm_time_value_changes(
    tmp_path: Path,
) -> None:
    # Given: Exact route/shared bytes and the current authenticated decision files.
    _write(tmp_path, _settings_copy())
    shared = tmp_path / MEASUREMENT_SETTINGS_PATH
    shutil.copyfile(_ROOT / MEASUREMENT_SETTINGS_PATH, shared)
    for source in _SETTINGS:
        target = tmp_path / source.relative_to(_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    before = [load_session_settings(tmp_path, path.relative_to(_ROOT)) for path in _SETTINGS]
    shared_bytes = shared.read_bytes()
    policy_path = tmp_path / "spec/decisions/MEAS-001.json"
    decision = load_json(policy_path, "MEAS-001")
    parameters = require_object(before[0].document["measurement_parameters"], "parameters")
    minimum = int(
        str(require_object(parameters["session_time_budget"], "budget")["warm_minimum_ns"])
    )
    changed_minimum = minimum - 1 if minimum > 1 else minimum + 1
    forward_budget = require_object(
        require_object(
            require_object(decision["normative_value"], "normative")[
                "ordinary_forward_session_completed_work"
            ],
            "forward session",
        )["selected_time_budget"],
        "selected budget",
    )
    assert forward_budget["warm_minimum_ns"] == minimum

    # When: Only that one MEAS value changes; no shared, route or engine file is touched.
    forward_budget["warm_minimum_ns"] = changed_minimum
    policy_path.write_bytes(canonical_json_bytes(decision))
    after = [load_session_settings(tmp_path, path.relative_to(_ROOT)) for path in _SETTINGS]

    # Then: Every route resolves it under the new decision digest, with other bytes unchanged.
    assert shared.read_bytes() == shared_bytes
    for original, changed in zip(before, after, strict=True):
        assert original.sha256 == changed.sha256
        assert original.measurement_settings == changed.measurement_settings
        assert original.document["decision_digests"] != changed.document["decision_digests"]
        parameters = require_object(changed.document["measurement_parameters"], "parameters")
        assert require_object(parameters["session_time_budget"], "budget")["warm_minimum_ns"] == (
            changed_minimum
        )
        previous = require_object(original.document["measurement_parameters"], "parameters")
        assert require_object(previous["session_time_budget"], "budget")["warm_minimum_ns"] == (
            minimum
        )


def test_should_refuse_per_route_settings_when_a_route_points_elsewhere(tmp_path: Path) -> None:
    # Given: A valid route attempting to select a separate measurement file.
    document = _settings_copy()
    document["measurement_settings"] = "benchmarks/route-specific-settings.json"
    path = _write(tmp_path, document)
    # When: Ordinary settings admission resolves its measurement method.
    with pytest.raises(
        BenchmarkError, match="all forward routes use the shared settings"
    ) as caught:
        load_session_settings(tmp_path, path)
    # Then: No route can fork sampling or precision through an alternate settings reference.
    assert caught.value.code == "BENCH_SESSION_SETTINGS"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        pytest.param("measurement_parameters", {}, "BENCH_SCHEMA_FIELDS", id="numeric-copy"),
        pytest.param("lock_identity", "/lock", "BENCH_SCHEMA_FIELDS", id="machine-lock"),
        pytest.param("measurement_policy", "MEAS-002", "BENCH_SESSION_SETTINGS", id="other-meas"),
        pytest.param("scenario_policy", "SCEN-002", "BENCH_SESSION_SETTINGS", id="other-scen"),
    ],
)
def test_should_refuse_shared_settings_when_policy_or_machine_inputs_are_committed(
    tmp_path: Path, field: str, value: object, code: str
) -> None:
    # Given: A shared reference file attempting to copy policy or machine inputs.
    path = _write(tmp_path, _settings_copy())
    shared_path = tmp_path / MEASUREMENT_SETTINGS_PATH
    shared = json.loads(shared_path.read_text())
    shared[field] = value
    shared_path.write_text(json.dumps(shared))
    # When: The ordinary settings reader resolves the file.
    with pytest.raises(BenchmarkError) as caught:
        load_session_settings(tmp_path, path)
    # Then: It refuses rather than selecting a second authority or committed observation.
    assert caught.value.code == code


def test_should_refuse_route_decision_pins_when_settings_must_resolve_current_decisions(
    tmp_path: Path,
) -> None:
    # Given: A route with an obsolete source-level decision pin.
    path = _write(tmp_path, _settings_copy())
    document = json.loads(path.read_text())
    document["decision_digests"] = {"MEAS-001": "0" * 64}
    path.write_text(json.dumps(document))
    # When: It is read as a current route.
    with pytest.raises(BenchmarkError) as caught:
        load_session_settings(tmp_path, path)
    # Then: Pins belong only in resolved plans, not in each editable route source.
    assert caught.value.code == "BENCH_SCHEMA_FIELDS"


def _unknown_field(document: JsonObject) -> None:
    document["notes"] = "unreviewed"


def _other_schema(document: JsonObject) -> None:
    document["schema"] = "kamerton.forward-session-settings/v2"


def _fp32_route(document: JsonObject) -> None:
    require_object(document["requested_execution"], "execution")["configuration_id"] = (
        "dotnet_optimized_cpu_simd_fp32"
    )


def _committed_lock(document: JsonObject) -> None:
    document["lock_identity"] = "/lock"


def _committed_profile(document: JsonObject) -> None:
    document["fitness"] = {"power_profile": "performance"}


def _other_method(document: JsonObject) -> None:
    document["measurement_basis"] = "unknown_forward_basis_v0"


def _unknown_cell_field(document: JsonObject) -> None:
    require_object(document["cell"], "cell")["route_binding"] = {}


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        pytest.param(_unknown_field, "BENCH_SCHEMA_FIELDS", id="unknown-field"),
        pytest.param(_other_schema, "BENCH_SESSION_SETTINGS", id="other-schema"),
        pytest.param(_fp32_route, "BENCH_SESSION_ROUTE", id="unreviewed-route"),
        pytest.param(_committed_lock, "BENCH_SCHEMA_FIELDS", id="committed-lock"),
        pytest.param(_committed_profile, "BENCH_SCHEMA_FIELDS", id="committed-profile"),
        pytest.param(_other_method, "BENCH_SCHEMA_FIELDS", id="other-method"),
        pytest.param(_unknown_cell_field, "BENCH_SCHEMA_FIELDS", id="unknown-cell-field"),
    ],
)
def test_should_refuse_settings_when_a_field_is_unreviewed_or_machine_specific(
    tmp_path: Path, mutation: Callable[[JsonObject], None], code: str
) -> None:
    # Given: an otherwise valid copy with one unreviewed or machine-specific change.
    document = _settings_copy()
    mutation(document)
    path = _write(tmp_path, document)
    # When: the preparation owner reads it.
    with pytest.raises(BenchmarkError) as caught:
        load_session_settings(tmp_path, path.relative_to(tmp_path))
    # Then: it refuses with the named reason before anything is written.
    assert caught.value.code == code


def test_should_refuse_settings_when_the_file_is_outside_the_repository(tmp_path: Path) -> None:
    # Given: a valid settings file outside the repository root.
    outside = _write(tmp_path / "outside", _settings_copy())
    (tmp_path / "repository").mkdir()
    # When: the preparation owner is pointed at it.
    with pytest.raises(BenchmarkError) as caught:
        load_session_settings(tmp_path / "repository", outside)
    # Then: plans never read settings from outside the checkout.
    assert caught.value.code == "BENCH_SESSION_SETTINGS"


def test_should_resolve_declared_timeouts_when_shared_forward_settings_are_loaded() -> None:
    # Given: the repository's committed shared forward settings and route plan.
    settings = load_synthetic_session_settings(_OPTIMIZED)
    # When: reading resolved measurement parameters and running parameter validation.
    parameters = require_object(settings.document["measurement_parameters"], "parameters")
    timeouts = require_object(parameters["timeouts"], "timeouts")
    # Then: non-collection build, preparation and memory-run timeouts match declared values.
    assert timeouts == {
        "build_timeout_seconds": 1800,
        "preparation_timeout_seconds": 600,
        "memory_run_timeout_seconds": 1800,
    }


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        pytest.param(lambda shared: shared.pop("timeouts"), "BENCH_SCHEMA_FIELDS", id="missing"),
        pytest.param(
            lambda shared: require_object(shared["timeouts"], "timeouts").pop(
                "build_timeout_seconds"
            ),
            "BENCH_SCHEMA_FIELDS",
            id="missing-field",
        ),
        pytest.param(
            lambda shared: require_object(shared["timeouts"], "timeouts").__setitem__(
                "extra_timeout", 60
            ),
            "BENCH_SCHEMA_FIELDS",
            id="unknown-field",
        ),
        pytest.param(
            lambda shared: require_object(shared["timeouts"], "timeouts").__setitem__(
                "preparation_timeout_seconds", 0
            ),
            "BENCH_SCHEMA_TYPE",
            id="zero-timeout",
        ),
        pytest.param(
            lambda shared: require_object(shared["timeouts"], "timeouts").__setitem__(
                "memory_run_timeout_seconds", 1801
            ),
            "BENCH_SCHEMA_TYPE",
            id="above-max-timeout",
        ),
        pytest.param(
            lambda shared: require_object(shared["timeouts"], "timeouts").__setitem__(
                "build_timeout_seconds", True
            ),
            "BENCH_SCHEMA_TYPE",
            id="boolean-timeout",
        ),
    ],
)
def test_should_refuse_shared_settings_when_timeouts_are_missing_or_invalid(
    tmp_path: Path, mutation: Callable[[JsonObject], None], code: str
) -> None:
    # Given: a shared forward-settings document whose explicit timeouts are broken in one way.
    path = _write(tmp_path, _settings_copy())
    shared_path = tmp_path / MEASUREMENT_SETTINGS_PATH
    shared = json.loads(shared_path.read_text())
    mutation(shared)
    shared_path.write_text(json.dumps(shared))
    # When: loading the session settings from the repository.
    with pytest.raises(BenchmarkError) as caught:
        load_session_settings(tmp_path, path)
    # Then: explicit admission fails cleanly with the named typed error.
    assert caught.value.code == code
