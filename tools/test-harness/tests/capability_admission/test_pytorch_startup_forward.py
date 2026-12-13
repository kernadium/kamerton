"""The eager comparator's probe follows actual inputs and outputs, not an activation cache."""

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.comparison import startup_forward
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes, load_json
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.ordinary.ordinary_requests import (
    inference_configuration,
    output_declaration,
)
from kamerton_benchmark.runtime.forward_probe_request import prepare_probe_forward
from kamerton_benchmark.storage.store import FileStore

_EXECUTION: JsonObject = {
    "engine_id": "python_pytorch",
    "backend_id": "pytorch",
    "provider_id": "torch",
    "target_id": "cpu",
    "device_id": "cpu",
}


def test_should_refuse_before_staging_when_eager_request_claims_another_selected_engine(
    tmp_path: Path,
) -> None:
    # Given: a PyTorch execution selected under a JAX engine ID.
    # When: ask the probe to stage its forward pass.
    with (
        closing(FileStore(tmp_path)) as store,
        pytest.raises(BenchmarkError, match="another engine"),
    ):
        prepare_probe_forward(
            tmp_path, StorageContext(store, store.root), {}, _EXECUTION, engine_id="python_jax"
        )
    # Then: refusal precedes any forward artifacts.
    assert not (tmp_path / "forward").exists()


def _reports(directory: Path) -> tuple[JsonObject, JsonObject]:
    weight: JsonObject = {
        **output_declaration("initial_parameters"),
        "sha256": "0" * 64,
        "byte_count": "136",
    }
    first: JsonObject = {"name": "input", "sha256": "a" * 64, "byte_count": "136"}
    profile: JsonObject = {
        "model_configuration": {"input_width": 2, "output_width": 2},
        "workload_configuration": {"batch_size": 1, "loss_identity": None},
        "steps": [{"input": {"sha256": first["sha256"], "byte_count": 136}}],
    }
    (directory / "forward").mkdir()
    (directory / "profile.json").write_bytes(canonical_json_bytes(profile))
    (directory / "forward/request.json").write_bytes(
        canonical_json_bytes({"configuration": inference_configuration(profile, _EXECUTION)})
    )
    initial: JsonObject = {"verb": "init", "requested_execution": _EXECUTION, "outputs": [weight]}
    forward: JsonObject = {
        "verb": "forward",
        "requested_execution": _EXECUTION,
        "inputs": [{**weight, "name": "parameters"}, first],
        "outputs": [{**output_declaration("output"), "sha256": "b" * 64, "byte_count": "136"}],
    }
    return initial, forward


def _alter_supervised_report(initial: JsonObject, forward: JsonObject, fault: str) -> None:
    if fault == "wrong-verb":
        initial["verb"] = "train"
    elif fault == "other-device":
        forward["requested_execution"] = {**_EXECUTION, "device_id": "gpu0"}
    elif fault == "replaced-masters":
        initial["outputs"] = [
            {**output_declaration("initial_parameters"), "sha256": "e" * 64, "byte_count": "136"}
        ]
    elif fault == "duplicate-masters":
        initial["outputs"] = [output_declaration("initial_parameters")] * 2
    elif fault == "absent-output":
        forward["outputs"] = []
    elif fault == "extra-cache":
        forward["outputs"] = [output_declaration("output"), output_declaration("activation_cache")]
    elif fault == "wrong-contract":
        forward["outputs"] = [{**output_declaration("output"), "contract_id": "other"}]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("none", ""),
        ("wrong-verb", "another route or verb"),
        ("other-device", "another route or verb"),
        ("replaced-masters", "initialized weights"),
        ("duplicate-masters", "initialized weights"),
        ("absent-output", "one ordinary forward output"),
        ("extra-cache", "one ordinary forward output"),
        ("wrong-contract", "one ordinary forward output"),
        ("other-model", "model or batch"),
        ("different-input", "first workload row"),
        ("ranked", "unranked PyTorch device"),
    ],
    ids=(
        "authentic",
        "verb",
        "device",
        "weights",
        "duplicates",
        "absent",
        "cache",
        "contract",
        "model",
        "input",
        "ranked",
    ),
)
def test_should_bind_supervised_forward_to_its_own_workload_when_observing_eager_pytorch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    # Given: the low-level reader has authenticated both artifacts; plant a disagreement above it.
    initial, forward = _reports(tmp_path)
    execution = _EXECUTION
    _alter_supervised_report(initial, forward, fault)
    if fault == "other-model":
        (tmp_path / "forward/request.json").write_bytes(canonical_json_bytes({"configuration": {}}))
    elif fault == "different-input":
        profile = load_json(tmp_path / "profile.json", "test workload")
        profile["steps"] = [{"input": {"sha256": "f" * 64, "byte_count": 136}}]
        (tmp_path / "profile.json").write_bytes(canonical_json_bytes(profile))
    elif fault == "ranked":
        execution = {**_EXECUTION, "engine_id": "python_triton"}
    observed: list[str] = []
    monkeypatch.setattr(
        startup_forward, "verify_untimed_response", lambda path: observed.append(path.name)
    )
    monkeypatch.setattr(
        startup_forward,
        "consume_completion",
        lambda path, *, generic: (
            {"preparation": initial, "forward": forward}[path.name] if generic else None
        ),
    )

    # When: verify the two supervised transactions together.
    # Then: only a forward matching the selected workload and its initialization is accepted.
    if message:
        with pytest.raises(BenchmarkError, match=message):
            startup_forward.verify_startup_forward(tmp_path, execution)
    else:
        startup_forward.verify_startup_forward(tmp_path, execution)
        assert observed == ["preparation", "forward"]
