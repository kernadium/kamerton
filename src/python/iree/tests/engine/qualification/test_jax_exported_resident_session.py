"""Resident ExportedResidentSession qualification, name-binding, and fail-closed tests."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from kamerton_canonical.configuration import parse_configuration, validate_configuration
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_test_support.graph_qualification import (
    assert_graph_phase_roles,
    judge_scenario_graph_phase,
    load_scenario_case_bundle,
    scenario_forward_name,
)

from engine.qualification.jax_exported_qualification_support import (
    CPU_ROUTE,
    GPU_ROUTE,
    _array_to_record,
    _decode_pack_map,
    _record_to_array,
    export_scenario_stablehlo_bundle,
    iree_route_runtime,
)
from kamerton_iree.engine.jax_exported import (
    ExportedGraphExecutionResult,
    ExportedResidentSession,
    ExportedScenarioManifest,
    ExportedSessionInputs,
    execute_exported_optimizer_step,
    load_exported_manifest,
)

SOURCE_ROOT = Path(__file__).resolve().parents[6]


def _pack_graph_records(
    manifest: ExportedScenarioManifest,
    captured: ExportedGraphExecutionResult,
) -> tuple[tuple[TensorRecord, ...], tuple[TensorRecord, ...]]:
    leaf_dtype_map = dict(
        zip(manifest.forward_leaf_names, manifest.forward_leaf_dtypes, strict=True)
    )
    forward_records = tuple(
        _array_to_record(
            leaf_name,
            captured.forward_arrays[leaf_name],
            TensorDType.BF16 if leaf_dtype_map[leaf_name] == "bf16" else TensorDType.FP32,
        )
        for leaf_name in manifest.forward_leaf_names
    )
    backward_records = (
        _array_to_record("loss", captured.loss, TensorDType.FP32),
        _array_to_record("input_gradient", captured.input_gradient, TensorDType.BF16),
        *(
            _array_to_record(name, captured.parameter_gradients[name], TensorDType.FP32)
            for name in manifest.parameter_names
        ),
    )
    return forward_records, backward_records


@pytest.mark.parametrize(
    "route",
    (
        pytest.param(GPU_ROUTE, marks=pytest.mark.rocm, id="hip"),
        pytest.param(CPU_ROUTE, id="cpu-local-task"),
    ),
)
def test_should_match_canonical_golden_when_resident_graph_session_runs(
    route: Mapping[str, str],
    tmp_path: Path,
) -> None:
    # Given: 1b/phase01 StableHLO bundle exported from kamerton_jax and canonical stored goldens.
    manifest = export_scenario_stablehlo_bundle(SOURCE_ROOT, "1b", tmp_path / "1b")
    bundle = load_scenario_case_bundle(SOURCE_ROOT, "1b")
    input_array = _record_to_array(next(iter(_decode_pack_map(bundle.input_bytes).values())))
    target_array = _record_to_array(next(iter(_decode_pack_map(bundle.target_bytes).values())))
    phase = bundle.phases[0]
    params = {
        name: _record_to_array(record)
        for name, record in _decode_pack_map(phase.starting_parameters_bytes()).items()
    }
    # When: ExportedResidentSession captures one step and repeats resident graph capture.
    with (
        iree_route_runtime(route, log_device=True),
        ExportedResidentSession(
            manifest, ExportedSessionInputs(params, input_array, target_array)
        ) as session,
    ):
        captured = session.capture_graph_step()
        repeated = session.capture_graph_step()
        final_params = session.read_parameters()
    forward_records, backward_records = _pack_graph_records(manifest, captured)
    # Then: outputs pass the canonical TOL-001 judge, steady loss matches, and params stay fixed.
    assert_graph_phase_roles(
        judge_scenario_graph_phase(
            phase, "forward", forward_records, forward_name=scenario_forward_name
        )
    )
    assert_graph_phase_roles(judge_scenario_graph_phase(phase, "backward", backward_records))
    assert float(repeated.loss) == float(captured.loss)
    for name in manifest.parameter_names:
        np.testing.assert_array_equal(final_params[name], params[name])


@pytest.mark.parametrize(
    "route",
    (
        pytest.param(GPU_ROUTE, marks=pytest.mark.rocm, id="hip"),
        pytest.param(CPU_ROUTE, id="cpu-local-task"),
    ),
)
def test_should_match_canonical_golden_when_resident_train_session_runs(
    route: Mapping[str, str],
    tmp_path: Path,
) -> None:
    # Given: 2a/apply01 exported bundle with starting parameters, optimizer state, and goldens.
    manifest = export_scenario_stablehlo_bundle(SOURCE_ROOT, "2a", tmp_path / "2a")
    bundle = load_scenario_case_bundle(SOURCE_ROOT, "2a")
    cfg_bytes = bundle.configuration_bytes
    configuration = validate_configuration(
        parse_configuration(
            cfg_bytes,
            expected_byte_count=len(cfg_bytes),
            expected_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
        )
    )
    input_array = _record_to_array(next(iter(_decode_pack_map(bundle.input_bytes).values())))
    target_array = _record_to_array(next(iter(_decode_pack_map(bundle.target_bytes).values())))
    phase = bundle.phases[0]
    params = {
        name: _record_to_array(record)
        for name, record in _decode_pack_map(phase.starting_parameters_bytes()).items()
    }
    state_records = _decode_pack_map(
        phase.read(f"{phase.phase_id}_starting_optimizer_state_tensorpack")
    )
    state_arrays = {
        name: _record_to_array(record)
        for name, record in state_records.items()
        if name != "optimizer_state.update_count"
    }
    freeze_bytes = phase.read(f"{phase.phase_id}_freeze_selection")
    freeze = decode_freeze_selection_json(
        configuration.model_configuration,
        freeze_bytes,
        expected_byte_count=len(freeze_bytes),
        expected_sha256=hashlib.sha256(freeze_bytes).hexdigest(),
    )
    frozen = decode_frozen_cohort_ordinals(
        freeze.update_cohort_ordinals, configuration.model_configuration
    )
    assert manifest.cohort_count is not None
    activity = np.array(
        [0 if ordinal in frozen else 1 for ordinal in range(manifest.cohort_count)], dtype=np.uint8
    )
    # When: resident forward/backward/optimizer steps run on device alongside standalone apply.
    with iree_route_runtime(route, log_device=True):
        with ExportedResidentSession(
            manifest,
            ExportedSessionInputs(
                params,
                input_array,
                target_array,
                optimizer_state_by_name=state_arrays,
                cohort_activity=activity,
            ),
        ) as session:
            captured = session.capture_graph_step()
            resident_loss = session.step_train()
            resident_params = session.read_parameters()
            resident_state = session.read_state()
            second_loss = session.step_train()
        standalone_opt = execute_exported_optimizer_step(
            manifest, params, captured.parameter_gradients, state_arrays, activity
        )
    forward_records, backward_records = _pack_graph_records(manifest, captured)
    # Then: graph roles pass TOL-001, step 1 matches standalone apply bit-for-bit, and step 2 runs.
    assert_graph_phase_roles(
        judge_scenario_graph_phase(
            phase, "forward", forward_records, forward_name=scenario_forward_name
        )
    )
    assert_graph_phase_roles(judge_scenario_graph_phase(phase, "backward", backward_records))
    assert np.isfinite(resident_loss) and resident_loss == float(captured.loss)
    assert np.isfinite(second_loss) and second_loss != resident_loss
    assert any(
        not np.array_equal(resident_params[name], params[name]) for name in manifest.parameter_names
    )
    for name in manifest.parameter_names:
        np.testing.assert_array_equal(resident_params[name], standalone_opt.parameters[name])
    assert set(resident_state) == set(standalone_opt.state_arrays)
    for name, expected_tensor in standalone_opt.state_arrays.items():
        np.testing.assert_array_equal(resident_state[name], expected_tensor)


def test_should_bind_same_shape_weights_by_manifest_name_when_input_order_is_permuted(
    tmp_path: Path,
) -> None:
    # Given: a valid 1b bundle and a permuted copy swapping same-shape up/gate weights in MLIR
    # and in manifest.json forward.input_names (while keeping manifest.parameter_names unchanged).
    base_dir = tmp_path / "base"
    base_manifest = export_scenario_stablehlo_bundle(SOURCE_ROOT, "1b", base_dir)
    bundle = load_scenario_case_bundle(SOURCE_ROOT, "1b")
    input_array = _record_to_array(next(iter(_decode_pack_map(bundle.input_bytes).values())))
    target_array = _record_to_array(next(iter(_decode_pack_map(bundle.target_bytes).values())))
    params = {
        name: _record_to_array(record)
        for name, record in _decode_pack_map(bundle.phases[0].starting_parameters_bytes()).items()
    }
    up_name = "blocks.00000000.up_projection.weight"
    gate_name = "blocks.00000000.gate_projection.weight"
    assert params[up_name].shape == params[gate_name].shape
    assert not np.array_equal(params[up_name], params[gate_name])

    perm_dir = tmp_path / "permuted"
    perm_dir.mkdir()
    for entry in base_dir.iterdir():
        (perm_dir / entry.name).write_bytes(entry.read_bytes())
    doc = json.loads((perm_dir / "manifest.json").read_text(encoding="utf-8"))
    fwd_names: list[str] = list(doc["forward"]["input_names"])
    up_idx = fwd_names.index(up_name)
    gate_idx = fwd_names.index(gate_name)
    fwd_names[up_idx], fwd_names[gate_idx] = fwd_names[gate_idx], fwd_names[up_idx]
    doc["forward"]["input_names"] = fwd_names

    mlir_path = perm_dir / doc["forward"]["mlir_filename"]
    mlir_text = mlir_path.read_text(encoding="utf-8")
    # First prove that permuting manifest.json alone (without swapping MLIR args) changes outputs.
    (perm_dir / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    misbound_manifest = load_exported_manifest(perm_dir)

    # Swap %arg{up_idx} and %arg{gate_idx} inside func.func @main's body (not parameter header).
    main_idx = mlir_text.index("func.func public @main")
    body_start = mlir_text.index("{\n", main_idx) + 2
    header = mlir_text[:body_start]
    body = mlir_text[body_start:]
    swapped_body = re.sub(
        rf"%arg(?:{up_idx}|{gate_idx})(?![0-9])",
        lambda match: f"%arg{gate_idx}" if match.group(0) == f"%arg{up_idx}" else f"%arg{up_idx}",
        body,
    )
    assert swapped_body != body
    swapped_mlir = header + swapped_body
    swapped_bytes = swapped_mlir.encode("utf-8")
    mlir_path.write_bytes(swapped_bytes)
    doc["forward"]["stablehlo_sha256"] = hashlib.sha256(swapped_bytes).hexdigest()
    (perm_dir / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    perm_manifest = load_exported_manifest(perm_dir)

    # When: baseline, misbound, and validly permuted bundles run on CPU local-task.
    with iree_route_runtime(CPU_ROUTE, log_device=True):
        with ExportedResidentSession(
            base_manifest, ExportedSessionInputs(params, input_array, target_array)
        ) as base_session:
            base_out = base_session.capture_graph_step()
        with ExportedResidentSession(
            misbound_manifest, ExportedSessionInputs(params, input_array, target_array)
        ) as misbound_session:
            misbound_out = misbound_session.capture_graph_step()
        with ExportedResidentSession(
            perm_manifest, ExportedSessionInputs(params, input_array, target_array)
        ) as perm_session:
            perm_out = perm_session.capture_graph_step()

    # Then: permuting manifest names alone alters loss (proving binding sensitivity), while
    # permuting both manifest names and MLIR body produces bit-identical leaves, loss, and grads.
    assert misbound_out.loss.tobytes() != base_out.loss.tobytes()
    assert base_out.loss.tobytes() == perm_out.loss.tobytes()
    assert base_out.input_gradient.tobytes() == perm_out.input_gradient.tobytes()
    for leaf_name in base_manifest.forward_leaf_names:
        assert (
            base_out.forward_arrays[leaf_name].tobytes()
            == perm_out.forward_arrays[leaf_name].tobytes()
        )
    for param_name in base_manifest.parameter_names:
        assert (
            base_out.parameter_gradients[param_name].tobytes()
            == perm_out.parameter_gradients[param_name].tobytes()
        )


def test_should_refuse_symlinked_bundle_or_leaf_when_manifest_is_loaded(tmp_path: Path) -> None:
    # Given: a valid exported bundle plus a symlinked bundle alias and a symlinked MLIR leaf.
    real_dir = tmp_path / "real_bundle"
    export_scenario_stablehlo_bundle(SOURCE_ROOT, "1b", real_dir)
    symlink_dir = tmp_path / "link_bundle"
    symlink_dir.symlink_to(real_dir)
    leaf_dir = tmp_path / "leaf_bundle"
    leaf_dir.mkdir()
    for entry in real_dir.iterdir():
        if entry.name == "graph_forward.mlir":
            (leaf_dir / entry.name).symlink_to(entry)
        else:
            (leaf_dir / entry.name).write_bytes(entry.read_bytes())
    # When: load_exported_manifest attempts to open either symlinked directory or leaf file.
    # Then: both symlinked locations are refused fail-closed via O_NOFOLLOW checks.
    with pytest.raises(ValueError, match=r"contains a symlink"):
        load_exported_manifest(symlink_dir)
    with pytest.raises(ValueError, match=r"missing or not a regular file"):
        load_exported_manifest(leaf_dir)


def test_should_refuse_fail_closed_when_manifest_names_or_session_bindings_are_invalid(
    tmp_path: Path,
) -> None:
    # Given: a valid 2a bundle copied into isolated directories with single contract violations.
    base_dir = tmp_path / "base"
    manifest = export_scenario_stablehlo_bundle(SOURCE_ROOT, "2a", base_dir)
    base_doc = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))

    def write_variant(name: str, mutate: dict[str, object]) -> Path:
        variant_dir = tmp_path / name
        variant_dir.mkdir()
        for entry in base_dir.iterdir():
            if entry.name != "manifest.json":
                (variant_dir / entry.name).write_bytes(entry.read_bytes())
        doc = json.loads(json.dumps(base_doc))
        doc.update(mutate)
        (variant_dir / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        return variant_dir

    bad_loss_dir = write_variant("bad_loss", {"loss_identity": "l1_loss"})
    half_opt_dir = write_variant("half_opt", {"optimizer_advance": None})
    dup_fwd = dict(base_doc["forward"])
    dup_fwd["input_names"] = [dup_fwd["input_names"][0], *dup_fwd["input_names"][:-1]]
    dup_name_dir = write_variant("dup_name", {"forward": dup_fwd})
    extra_fwd = dict(base_doc["forward"])
    extra_fwd["output_names"] = [*extra_fwd["output_names"], "bogus_output"]
    extra_name_dir = write_variant("extra_name", {"forward": extra_fwd})

    bundle = load_scenario_case_bundle(SOURCE_ROOT, "2a")
    input_array = _record_to_array(next(iter(_decode_pack_map(bundle.input_bytes).values())))
    target_array = _record_to_array(next(iter(_decode_pack_map(bundle.target_bytes).values())))
    params = {
        name: _record_to_array(record)
        for name, record in _decode_pack_map(bundle.phases[0].starting_parameters_bytes()).items()
    }

    # When: invalid manifest fields, duplicate/extra module names, or half-bound inputs are passed.
    # Then: every malformed payload fails closed with a descriptive ValueError.
    with pytest.raises(ValueError, match=r"unsupported exported manifest loss_identity: 'l1_loss'"):
        load_exported_manifest(bad_loss_dir)
    with pytest.raises(
        ValueError,
        match=r"exported manifest optimizer fields must be all present or all absent",
    ):
        load_exported_manifest(half_opt_dir)
    with pytest.raises(ValueError, match=r"graph_forward inputs contains duplicate names"):
        load_exported_manifest(dup_name_dir)
    with pytest.raises(ValueError, match=r"graph_forward outputs names .* do not match expected"):
        load_exported_manifest(extra_name_dir)
    with (
        iree_route_runtime(CPU_ROUTE, log_device=True),
        pytest.raises(
            ValueError,
            match=r"ExportedSessionInputs must provide both optimizer_state_by_name and "
            r"cohort_activity or neither",
        ),
    ):
        ExportedResidentSession(
            manifest,
            ExportedSessionInputs(
                params,
                input_array,
                target_array,
                cohort_activity=np.ones((manifest.cohort_count or 1,), dtype=np.uint8),
            ),
        )
