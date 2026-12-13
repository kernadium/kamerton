"""Unit and admission controls for the PyTorch FP32 tenfold setup drift stop."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_admission import (
    PyTorchTimingRoute,
    evaluate_pytorch_fp32_timing_guard,
    require_pytorch_fp32_timing_admission,
)
from kamerton_benchmark.runtime.pytorch_fp32_guard import (
    EXPECTED_PYTORCH_FP32_ROWS,
    PYTORCH_ENGINE_ID,
    PYTORCH_FP32_DEVICE_BASELINES,
    PYTORCH_FP32_DRIFT_ERROR,
    PYTORCH_FP32_GUARD_ERROR,
    PYTORCH_FP32_GUARD_METRIC,
    PYTORCH_FP32_GUARD_PINNED_RUNTIME,
    PYTORCH_FP32_GUARD_SCHEMA,
    PYTORCH_FP32_GUARD_SUITE_SHA256,
    build_pytorch_fp32_guard_observation,
    extract_pytorch_fp32_guard_rows,
    requires_pytorch_fp32_timing_guard,
)

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE_TREE = "1" * 40
_SOURCE_COMMIT = "2" * 40
_CPU_PEAK = Decimal("9.5367431640625e-7")
_CPU_CEILING = Decimal("9.5367431640625e-6")
_ROCM_PEAK = Decimal("2.384185791015625e-6")
_ROCM_CEILING = Decimal("2.384185791015625e-5")

# Representative CPU and ROCm peak rows plus exact-zero 1-adv row; other rows stay below peak.
_SPECIAL_ROWS: dict[str, dict[tuple[str, str, str], tuple[float, float]]] = {
    "cpu": {
        ("1-adv", "apply01", "logits"): (0.0, 0.0),
        ("2b", "apply02", "logits"): (9.5367431640625e-7, 1.6683883648008712e-7),
    },
    "cuda": {
        ("1-adv", "apply01", "logits"): (0.0, 0.0),
        ("2b", "apply02", "logits"): (2.384185791015625e-6, 2.951821872911448e-7),
    },
}
_DEFAULT_ROW_DIFF: dict[str, tuple[float, float]] = {
    "cpu": (5.960464477539062e-7, 1.7604973935892547e-7),
    "cuda": (1.0728836059570312e-6, 2.427262321617599e-7),
}


def _pytorch_execution(target: Literal["cpu", "rocm"], dtype: str = "fp32") -> JsonObject:
    return {
        "engine_id": PYTORCH_ENGINE_ID,
        "backend_id": "pytorch",
        "provider_id": "torch",
        "configuration_id": f"pytorch_{target}_{dtype}",
        "target_id": target,
        "device_id": "cpu" if target == "cpu" else "gpu0",
        "master_dtype": "fp32",
        "compute_dtype": dtype,
        "accumulation_dtype": "fp32",
        "storage_dtype": dtype,
        "materialization_permission": "forbid",
    }


def _source_binding(source_commit: str | None = _SOURCE_COMMIT) -> JsonObject:
    return {
        "source_object_format": "sha1",
        "source_tree": _SOURCE_TREE,
        "source_commit": source_commit,
    }


def _fp32_rows(torch_device: Literal["cpu", "cuda"]) -> list[JsonObject]:
    rows: list[JsonObject] = []
    for roster, phase, site, elements in sorted(EXPECTED_PYTORCH_FP32_ROWS):
        max_abs, rms = _SPECIAL_ROWS[torch_device].get(
            (roster, phase, site), _DEFAULT_ROW_DIFF[torch_device]
        )
        rows.append(
            {
                "suite": PYTORCH_FP32_GUARD_SUITE_SHA256,
                "device": torch_device,
                "torch": PYTORCH_FP32_GUARD_PINNED_RUNTIME,
                "roster": roster,
                "mode": "fp32",
                "phase": phase,
                "site": site,
                "expected_dtype": "torch.float32",
                "observed_dtype": "torch.float32",
                "elements": elements,
                "max_abs": max_abs,
                "rms": rms,
            }
        )
    return rows


def _observation(
    torch_device: Literal["cpu", "cuda"],
    *,
    rows: list[JsonObject] | None = None,
    source_commit: str | None = _SOURCE_COMMIT,
) -> JsonObject:
    return build_pytorch_fp32_guard_observation(
        _fp32_rows(torch_device) if rows is None else rows,
        device=torch_device,
        source=_source_binding(source_commit),
    )


def _write_canonical(root: Path, relative: str, document: JsonObject) -> JsonObject:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(document)
    target.write_bytes(payload)
    return {"path": relative, "byte_count": len(payload), "sha256": sha256_bytes(payload)}


def _write_runtime(
    root: Path,
    relative: str = "evidence/runtime-identity.json",
    *,
    torch_version: str = PYTORCH_FP32_GUARD_PINNED_RUNTIME,
    source_tree: str = _SOURCE_TREE,
) -> JsonObject:
    doc: JsonObject = {
        "kind": "interpreted_runtime",
        "engine_id": PYTORCH_ENGINE_ID,
        **_source_binding(),
        "source_tree": source_tree,
        "packages": [{"name": "torch", "version": torch_version}],
    }
    return _write_canonical(root, relative, doc)


def _set_row_max_abs(
    observation: JsonObject, roster: str, phase: str, site: str, value: JsonValue
) -> None:
    rows = cast(list[JsonObject], observation["rows"])
    target = next(
        row for row in rows if (row["roster"], row["phase"], row["site"]) == (roster, phase, site)
    )
    target["max_abs"] = value


type _Mutator = Callable[[JsonObject, JsonObject, JsonObject], str | None]


def _rows_of(observation: JsonObject) -> list[JsonObject]:
    return cast(list[JsonObject], observation["rows"])


def _set_field(slot: Literal["row", "obs", "exe", "src"], field: str, value: JsonValue) -> _Mutator:
    def _mutate(obs: JsonObject, exe: JsonObject, src: JsonObject) -> str | None:
        {"row": _rows_of(obs)[0], "obs": obs, "exe": exe, "src": src}[slot][field] = value
        return PYTORCH_FP32_GUARD_PINNED_RUNTIME

    return _mutate


def _set_all(obs_field: str, row_field: str, value: str) -> _Mutator:
    def _mutate(obs: JsonObject, _exe: JsonObject, _src: JsonObject) -> str | None:
        obs[obs_field] = value
        for row in _rows_of(obs):
            row[row_field] = value
        return PYTORCH_FP32_GUARD_PINNED_RUNTIME

    return _mutate


def _replace(slot: Literal["obs", "exe"], replacement: Callable[[], JsonObject]) -> _Mutator:
    def _mutate(obs: JsonObject, exe: JsonObject, _src: JsonObject) -> str | None:
        target = obs if slot == "obs" else exe
        target.clear()
        target.update(replacement())
        return PYTORCH_FP32_GUARD_PINNED_RUNTIME

    return _mutate


def _edit_rows(action: Literal["drop", "dup", "add"]) -> _Mutator:
    def _mutate(obs: JsonObject, _exe: JsonObject, _src: JsonObject) -> str | None:
        rows = _rows_of(obs)
        if action == "drop":
            rows.pop()
        elif action == "dup":
            rows[0] = copy.deepcopy(rows[1])
        else:
            rows.append({**rows[0], "roster": "99"})
        return PYTORCH_FP32_GUARD_PINNED_RUNTIME

    return _mutate


_INVALID_MUTATIONS: dict[str, _Mutator] = {
    "missing-row": _edit_rows("drop"),
    "duplicate-row": _edit_rows("dup"),
    "extra-row": _edit_rows("add"),
    "wrong-elements": _set_field("row", "elements", 999),
    "nan-max-abs": _set_field("row", "max_abs", float("nan")),
    "inf-max-abs": _set_field("row", "max_abs", float("inf")),
    "negative-max-abs": _set_field("row", "max_abs", -1.0e-7),
    "bool-max-abs": _set_field("row", "max_abs", False),
    "nan-rms": _set_field("row", "rms", float("nan")),
    "row-bf16-mode": _set_field("row", "mode", "bf16"),
    "row-bf16-dtype": _set_field("row", "observed_dtype", "torch.bfloat16"),
    "wrong-torch-version": _set_all("torch_version", "torch", "2.15.0+rocm10.1.0"),
    "runtime-mismatch": lambda _obs, _exe, _src: "2.14.1+rocm10.1.0",
    "wrong-suite": _set_all("suite_sha256", "suite", "a" * 64),
    "cross-device-cpu-on-rocm": _replace("exe", lambda: _pytorch_execution("rocm", "fp32")),
    "cross-device-rocm-on-cpu": _replace("obs", lambda: _observation("cuda")),
    "wrong-source-tree": _set_field("src", "source_tree", "f" * 40),
    "wrong-source-format": _set_field("obs", "source_object_format", "md5"),
    "wrong-source-commit": _set_field("obs", "source_commit", "not-a-hex-digest"),
    "mixed-compute-storage-dtype": _set_field("exe", "storage_dtype", "bf16"),
    "mismatched-device-id": _set_field("exe", "device_id", "gpu0"),
    "non-pytorch-execution": _set_field("exe", "engine_id", "python_jax"),
}


@pytest.mark.parametrize(
    "target,torch_device,expected_peak,expected_ceiling",
    [
        pytest.param("cpu", "cpu", _CPU_PEAK, _CPU_CEILING, id="cpu"),
        pytest.param("rocm", "cuda", _ROCM_PEAK, _ROCM_CEILING, id="rocm"),
    ],
)
def test_should_admit_pytorch_fp32_timing_when_device_peak_is_within_tenfold_ceiling(
    target: Literal["cpu", "rocm"],
    torch_device: Literal["cpu", "cuda"],
    expected_peak: Decimal,
    expected_ceiling: Decimal,
) -> None:
    # Given: a complete 15-row FP32 observation extracted from mixed BF16 + FP32 JSONL.
    fp32_rows = _fp32_rows(torch_device)
    bf16_row: JsonObject = {
        **fp32_rows[0],
        "mode": "bf16",
        "expected_dtype": "torch.bfloat16",
        "observed_dtype": "torch.bfloat16",
        "max_abs": 0.0625,
        "rms": 0.0066,
    }
    jsonl = b"\n".join(canonical_json_bytes(row) for row in [bf16_row, *fp32_rows]) + b"\n"
    observation = _observation(torch_device, rows=extract_pytorch_fp32_guard_rows(jsonl))
    assert observation["schema"] == PYTORCH_FP32_GUARD_SCHEMA
    # When: timing admission evaluates the device-peak drift stop against the repository suite.
    verdict = evaluate_pytorch_fp32_timing_guard(
        observation,
        execution=_pytorch_execution(target, "fp32"),
        expected_source=_source_binding(),
        expected_runtime=PYTORCH_FP32_GUARD_PINNED_RUNTIME,
        suite_root=_ROOT,
    )
    # Then: timing admission passes with explicit non-accuracy-verdict metadata.
    assert verdict.admitted_for_timing is True and verdict.guard_kind == "fp32_setup_drift_stop"
    assert verdict.metric == PYTORCH_FP32_GUARD_METRIC and verdict.is_accuracy_verdict is False
    assert verdict.fp32_accuracy_verdict == "not_declared"
    assert verdict.bf16_comparison_effect == "none"
    assert verdict.device_class == target and verdict.torch_device == torch_device
    assert verdict.row_count == len(EXPECTED_PYTORCH_FP32_ROWS)
    assert verdict.baseline_peak_abs_diff == expected_peak
    assert verdict.tenfold_stop_ceiling == expected_ceiling
    assert verdict.observed_peak_abs_diff == expected_peak
    assert ("2b", "apply02", "logits") in verdict.peak_rows
    projected = verdict.to_json()
    assert projected["is_accuracy_verdict"] is False
    assert projected["fp32_accuracy_verdict"] == "not_declared"
    assert projected["bf16_comparison_effect"] == "none"


@pytest.mark.parametrize(
    "target,torch_device,ceiling",
    [
        pytest.param("cpu", "cpu", _CPU_CEILING, id="cpu"),
        pytest.param("rocm", "cuda", _ROCM_CEILING, id="rocm"),
    ],
)
def test_should_admit_at_tenfold_and_refuse_above_when_device_peak_crosses_ceiling(
    target: Literal["cpu", "rocm"],
    torch_device: Literal["cpu", "cuda"],
    ceiling: Decimal,
) -> None:
    # Given: a complete 15-row observation at the exact tenfold ceiling and 1 ULP above it.
    at_ceiling = _observation(torch_device)
    _set_row_max_abs(at_ceiling, "2b", "apply02", "logits", float(ceiling))
    above = copy.deepcopy(at_ceiling)
    _set_row_max_abs(above, "2b", "apply02", "logits", math.nextafter(float(ceiling), math.inf))
    exe, src, rt = (
        _pytorch_execution(target, "fp32"),
        _source_binding(),
        PYTORCH_FP32_GUARD_PINNED_RUNTIME,
    )
    # When: both observations are checked for PyTorch FP32 timing admission.
    verdict = evaluate_pytorch_fp32_timing_guard(
        at_ceiling, execution=exe, expected_source=src, expected_runtime=rt
    )
    with pytest.raises(BenchmarkError) as refusal:
        evaluate_pytorch_fp32_timing_guard(
            above, execution=exe, expected_source=src, expected_runtime=rt
        )
    # Then: exact 10x passes while >10x refuses timing admission with next-step guidance.
    assert verdict.observed_peak_abs_diff == ceiling
    assert refusal.value.code == PYTORCH_FP32_DRIFT_ERROR
    message = str(refusal.value)
    assert target in message and "Timing admission stopped" in message
    assert "not an FP32 accuracy verdict" in message


@pytest.mark.parametrize(
    "target,torch_device,small_nonzero,over_ceiling",
    [
        pytest.param("cpu", "cpu", 1.0e-7, 1.0e-5, id="cpu"),
        pytest.param("rocm", "cuda", 5.0e-7, 2.5e-5, id="rocm"),
    ],
)
def test_should_guard_zero_baseline_roster_1_adv_when_peak_stays_under_or_exceeds_ceiling(
    target: Literal["cpu", "rocm"],
    torch_device: Literal["cpu", "cuda"],
    small_nonzero: float,
    over_ceiling: float,
) -> None:
    # Given: roster 1-adv (exact zero baseline) set first below and then above the 10x ceiling.
    below = _observation(torch_device)
    _set_row_max_abs(below, "1-adv", "apply01", "logits", small_nonzero)
    above = _observation(torch_device)
    _set_row_max_abs(above, "1-adv", "apply01", "logits", over_ceiling)
    # When: the device-peak guard evaluates both observations.
    verdict = evaluate_pytorch_fp32_timing_guard(
        below, execution=_pytorch_execution(target, "fp32"), expected_source=_source_binding()
    )
    with pytest.raises(BenchmarkError) as refusal:
        evaluate_pytorch_fp32_timing_guard(
            above, execution=_pytorch_execution(target, "fp32"), expected_source=_source_binding()
        )
    # Then: small nonzero 1-adv does not trigger a byte-identity rule, while a >10x spike stops.
    assert verdict.admitted_for_timing is True
    assert refusal.value.code == PYTORCH_FP32_DRIFT_ERROR
    assert "1-adv" in str(refusal.value)


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("missing-row", id="missing-row"),
        pytest.param("duplicate-row", id="duplicate-row"),
        pytest.param("extra-row", id="extra-row"),
        pytest.param("wrong-elements", id="wrong-elements"),
        pytest.param("nan-max-abs", id="nan-max-abs"),
        pytest.param("inf-max-abs", id="inf-max-abs"),
        pytest.param("negative-max-abs", id="negative-max-abs"),
        pytest.param("bool-max-abs", id="bool-max-abs"),
        pytest.param("nan-rms", id="nan-rms"),
        pytest.param("row-bf16-mode", id="row-bf16-mode"),
        pytest.param("row-bf16-dtype", id="row-bf16-dtype"),
        pytest.param("wrong-torch-version", id="wrong-torch-version"),
        pytest.param("runtime-mismatch", id="runtime-mismatch"),
        pytest.param("wrong-suite", id="wrong-suite"),
        pytest.param("cross-device-cpu-on-rocm", id="cross-device-cpu-on-rocm"),
        pytest.param("cross-device-rocm-on-cpu", id="cross-device-rocm-on-cpu"),
        pytest.param("wrong-source-tree", id="wrong-source-tree"),
        pytest.param("wrong-source-format", id="wrong-source-format"),
        pytest.param("wrong-source-commit", id="wrong-source-commit"),
        pytest.param("mixed-compute-storage-dtype", id="mixed-compute-storage-dtype"),
        pytest.param("mismatched-device-id", id="mismatched-device-id"),
        pytest.param("non-pytorch-execution", id="non-pytorch-execution"),
    ],
)
def test_should_refuse_pytorch_fp32_guard_when_binding_or_row_data_is_invalid(kind: str) -> None:
    # Given: a valid PyTorch FP32 observation mutated to break one binding, closure or value rule.
    observation = _observation("cpu")
    execution = _pytorch_execution("cpu", "fp32")
    source = _source_binding()
    expected_runtime = _INVALID_MUTATIONS[kind](observation, execution, source)
    # When: timing admission evaluates the mutated observation.
    with pytest.raises(BenchmarkError) as refusal:
        evaluate_pytorch_fp32_timing_guard(
            observation,
            execution=execution,
            expected_source=source,
            expected_runtime=expected_runtime,
        )
    # Then: the guard fails closed with BENCH_PYTORCH_FP32_GUARD.
    assert refusal.value.code == PYTORCH_FP32_GUARD_ERROR


def test_should_refuse_when_repository_canonical_suite_digest_differs(tmp_path: Path) -> None:
    # Given: a checkout whose canonical-reference-status.json points to a different suite SHA-256.
    _write_canonical(
        tmp_path, "spec/canonical-reference-status.json", {"suite_manifest": {"sha256": "b" * 64}}
    )
    # When: the guard cross-checks the pinned baseline against the repository status.
    with pytest.raises(BenchmarkError) as refusal:
        evaluate_pytorch_fp32_timing_guard(
            _observation("cpu"),
            execution=_pytorch_execution("cpu", "fp32"),
            expected_source=_source_binding(),
            suite_root=tmp_path,
        )
    # Then: stale sizing baselines cannot attest a changed canonical suite.
    assert refusal.value.code == PYTORCH_FP32_GUARD_ERROR


def test_should_refuse_when_repository_canonical_suite_status_is_missing(tmp_path: Path) -> None:
    # Given: a valid PyTorch runtime and FP32 guard closure under a root without suite status.
    runtime_ref = _write_runtime(tmp_path)
    clean_ref = _write_canonical(tmp_path, "evidence/fp32-guard.json", _observation("cpu"))
    route = PyTorchTimingRoute(
        _pytorch_execution("cpu", "fp32"), [runtime_ref, clean_ref], _source_binding()
    )
    # When: preflight/prepare checks with suite_root=tmp_path while retained replay omits it.
    with pytest.raises(BenchmarkError) as eval_refusal:
        evaluate_pytorch_fp32_timing_guard(
            _observation("cpu"),
            execution=route.execution,
            expected_source=_source_binding(),
            suite_root=tmp_path,
        )
    with pytest.raises(BenchmarkError) as admit_refusal:
        require_pytorch_fp32_timing_admission(tmp_path, route, suite_root=tmp_path)
    retained_verdict = require_pytorch_fp32_timing_admission(tmp_path, route, suite_root=None)
    # Then: missing status refuses fail-closed when suite_root is given, and passes only if None.
    assert eval_refusal.value.code == PYTORCH_FP32_GUARD_ERROR
    assert "canonical-reference-status.json" in str(eval_refusal.value)
    assert admit_refusal.value.code == PYTORCH_FP32_GUARD_ERROR
    assert "canonical-reference-status.json" in str(admit_refusal.value)
    assert retained_verdict is not None and retained_verdict.admitted_for_timing is True
    (tmp_path / "spec/canonical-reference-status.json").mkdir(parents=True)
    with pytest.raises(BenchmarkError) as dir_refusal:
        require_pytorch_fp32_timing_admission(tmp_path, route, suite_root=tmp_path)
    assert dir_refusal.value.code == PYTORCH_FP32_GUARD_ERROR


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"\xef\xbb\xbf{}", id="utf8-bom"),
        pytest.param(b"\xff\xfe", id="invalid-utf8"),
        pytest.param(b'{"mode":"fp32"}\n\n', id="blank-line"),
        pytest.param(b'{"mode":"fp32","max_abs":NaN}\n', id="nan-token"),
        pytest.param(b'{"mode":"fp16"}\n', id="unsupported-mode"),
    ],
)
def test_should_refuse_pytorch_replay_jsonl_when_payload_is_malformed(payload: bytes) -> None:
    # Given: malformed or non-finite JSONL replay bytes.
    # When: FP32 row extraction parses the payload strictly.
    with pytest.raises(BenchmarkError) as refusal:
        extract_pytorch_fp32_guard_rows(payload)
    # Then: strict parsing fails closed instead of silently skipping invalid lines.
    assert refusal.value.code in {PYTORCH_FP32_GUARD_ERROR, "BENCH_JSON_INVALID"}


def test_should_skip_fp32_drift_guard_when_route_is_non_pytorch_or_untimed(
    tmp_path: Path,
) -> None:
    # Given: non-PyTorch FP32 plus untimed and timed PyTorch FP32 and BF16 executions.
    jax_fp32: JsonObject = {
        **_pytorch_execution("cpu", "fp32"),
        "engine_id": "python_jax",
        "backend_id": "cpu_jax",
    }
    pt_fp32, pt_bf16 = _pytorch_execution("cpu", "fp32"), _pytorch_execution("rocm", "bf16")
    # When: timing admission checks whether the FP32 setup drift guard applies.
    assert requires_pytorch_fp32_timing_guard(jax_fp32) is False
    assert requires_pytorch_fp32_timing_guard(pt_fp32) is True
    assert requires_pytorch_fp32_timing_guard(pt_bf16) is True
    admit = require_pytorch_fp32_timing_admission
    assert admit(tmp_path, PyTorchTimingRoute(jax_fp32, []), suite_root=tmp_path) is None
    assert (
        admit(tmp_path, PyTorchTimingRoute(pt_fp32, []), suite_root=tmp_path, measured=False)
        is None
    )
    assert (
        admit(tmp_path, PyTorchTimingRoute(pt_bf16, []), suite_root=tmp_path, measured=False)
        is None
    )
    # Then: both timed PyTorch FP32 and timed PyTorch BF16 refuse missing FP32 guard evidence.
    for timed_execution in (pt_fp32, pt_bf16):
        with pytest.raises(BenchmarkError) as refusal:
            admit(tmp_path, PyTorchTimingRoute(timed_execution, []), suite_root=tmp_path)
        assert refusal.value.code == PYTORCH_FP32_GUARD_ERROR


@pytest.mark.parametrize(
    "target,torch_device,mode",
    [
        pytest.param("cpu", "cpu", "fp32", id="cpu-fp32"),
        pytest.param("rocm", "cuda", "fp32", id="rocm-fp32"),
        pytest.param("cpu", "cpu", "bf16", id="cpu-bf16"),
        pytest.param("rocm", "cuda", "bf16", id="rocm-bf16"),
    ],
)
def test_should_enforce_retained_guard_when_pytorch_timing_is_admitted(
    tmp_path: Path,
    target: Literal["cpu", "rocm"],
    torch_device: Literal["cpu", "cuda"],
    mode: Literal["fp32", "bf16"],
) -> None:
    # Given: an authenticated runtime-input closure with PyTorch runtime identity and FP32 guard.
    _write_canonical(
        tmp_path,
        "spec/canonical-reference-status.json",
        {"suite_manifest": {"sha256": PYTORCH_FP32_GUARD_SUITE_SHA256}},
    )
    rt_ref = _write_runtime(tmp_path)
    clean_ref = _write_canonical(tmp_path, "evidence/fp32-clean.json", _observation(torch_device))
    drifted = _observation(torch_device)
    ceiling = PYTORCH_FP32_DEVICE_BASELINES[target].tenfold_stop_ceiling
    _set_row_max_abs(drifted, "2b", "apply02", "logits", math.nextafter(float(ceiling), math.inf))
    drift_ref = _write_canonical(tmp_path, "evidence/fp32-drift.json", drifted)
    bf16_ref = _write_canonical(
        tmp_path, "evidence/bf16-guard.json", {**_observation(torch_device), "dtype": "bf16"}
    )
    exe, src = _pytorch_execution(target, mode), _source_binding()
    admit = require_pytorch_fp32_timing_admission
    # When: timing admission checks clean, drifted, missing, bf16-guard and tampered closures.
    verdict = admit(
        tmp_path, PyTorchTimingRoute(exe, [rt_ref, clean_ref], src), suite_root=tmp_path
    )
    # Then: clean FP32 evidence admits both FP32 & BF16 timing; drifted/missing/bf16 fail closed.
    assert verdict is not None and verdict.admitted_for_timing is True
    assert verdict.device_class == target and verdict.is_accuracy_verdict is False
    assert verdict.bf16_comparison_effect == "none"
    with pytest.raises(BenchmarkError) as drift_refusal:
        admit(tmp_path, PyTorchTimingRoute(exe, [rt_ref, drift_ref], src), suite_root=tmp_path)
    assert drift_refusal.value.code == PYTORCH_FP32_DRIFT_ERROR
    wrong_rt = _write_runtime(tmp_path, "evidence/rt-ver.json", torch_version="2.14.9+rocm10.1.0")
    wrong_src = _write_runtime(tmp_path, "evidence/rt-src.json", source_tree="e" * 40)
    bad_routes = (
        PyTorchTimingRoute(exe, [rt_ref]),
        PyTorchTimingRoute(exe, [rt_ref, bf16_ref]),
        PyTorchTimingRoute(exe, [rt_ref, {**clean_ref, "role": "binary_identity"}]),
        PyTorchTimingRoute(exe, [rt_ref, clean_ref, clean_ref]),
        PyTorchTimingRoute(exe, [wrong_rt, clean_ref]),
        PyTorchTimingRoute(exe, [wrong_src, clean_ref], src),
    )
    for bad_route in bad_routes:
        with pytest.raises(BenchmarkError) as guard_refusal:
            admit(tmp_path, bad_route, suite_root=tmp_path)
        assert guard_refusal.value.code == PYTORCH_FP32_GUARD_ERROR
    pretty = b"{\n" + canonical_json_bytes(_observation(torch_device))[1:]
    (tmp_path / "evidence/pretty.json").write_bytes(pretty)
    pretty_ref: JsonObject = {
        "path": "evidence/pretty.json",
        "byte_count": len(pretty),
        "sha256": sha256_bytes(pretty),
    }
    with pytest.raises(BenchmarkError) as canon_refusal:
        admit(tmp_path, PyTorchTimingRoute(exe, [rt_ref, pretty_ref]), suite_root=tmp_path)
    assert canon_refusal.value.code == "BENCH_JSON_CANONICAL"
