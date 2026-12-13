"""PROTOCOL-001 provenance, fingerprint, cache, gradient, compatibility, and later-apply tests."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import rfc8785
from runner.test_runner_cli import (
    _protocol_request,
    _run_init_fixture,
    _run_protocol,
    _small_config,
)
from runner.test_runner_cli import _write_file as _write
from runner.test_runner_training_verbs import (
    _EMPTY_FREEZE,
    _JSON_INIT,
    _JSON_PROTOCOL,
    _JSON_STATE,
    _TPK,
    _assert_refusal,
    _config_sha256,
    _expected_generation_id,
    _replace_input,
    _run_backward_request,
    _run_cache_backward_request,
    _state_inputs,
    _state_outputs,
    _step_inputs,
)

_STEP_OUTPUTS = [
    {"name": "output", "path": "outputs/output.tpk", **_TPK},
    {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
    {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
    *_state_outputs(),
]


def _flip_hex(digest: str) -> str:
    return ("1" if digest[0] == "0" else "0") + digest[1:]


def _assert_exit2(rc: int, report: dict[str, Any], message_fragment: str) -> None:
    _assert_refusal(
        rc,
        report,
        expected_code=2,
        expected_status="usage_or_configuration_error",
        message_fragment=message_fragment,
    )


def _run_step_request(
    work_dir: Path, request_id: str, config: dict[str, Any], inputs: list[dict[str, str]]
) -> tuple[int, dict[str, Any]]:
    inp, tgt = _step_inputs(work_dir, "", 0.25, 0.5)
    req = work_dir / "request.json"
    req.write_bytes(
        _protocol_request(
            request_id,
            "train-step",
            configuration=config,
            inputs=[*inputs, {"name": "input", **_TPK, **inp}, {"name": "target", **_TPK, **tgt}],
            expected_outputs=_STEP_OUTPUTS,
        )
    )
    return _run_protocol("train-step", req, work_dir / "outputs/report.json")


def _run_apply_request(
    work_dir: Path,
    request_id: str,
    config: dict[str, Any],
    state_inputs: list[dict[str, str]],
    grad_dir: Path,
) -> tuple[int, dict[str, Any]]:
    grad = _write(work_dir, "gradients.tpk", (grad_dir / "outputs/gradients.tpk").read_bytes())
    rep = _write(work_dir, "gradients-report.json", (grad_dir / "outputs/report.json").read_bytes())
    req = work_dir / "request.json"
    req.write_bytes(
        _protocol_request(
            request_id,
            "apply-optimizer",
            configuration=config,
            inputs=[
                *state_inputs,
                {"name": "gradient_snapshot", **_TPK, **grad},
                {"name": "gradient_snapshot_report", **_JSON_PROTOCOL, **rep},
            ],
            expected_outputs=_state_outputs(),
        )
    )
    return _run_protocol("apply-optimizer", req, work_dir / "outputs/report.json")


def _rewrite_initial_lineage(
    work_dir: Path,
    init_dir: Path,
    *,
    init_updates: dict[str, Any] | None = None,
    desc_updates: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    work_dir.mkdir()
    inputs, descriptor = _state_inputs(init_dir, work_dir)
    init_doc = json.loads((init_dir / "outputs/init-record.json").read_text(encoding="utf-8"))
    if init_updates:
        init_doc.update(init_updates)
    init_bytes = rfc8785.dumps(cast(Any, init_doc))
    ledger_doc = json.loads((init_dir / "outputs/ledger.json").read_text(encoding="utf-8"))
    ledger_doc["initialization_event_identity_sha256"] = hashlib.sha256(init_bytes).hexdigest()
    ledger_bytes = rfc8785.dumps(cast(Any, ledger_doc))
    desc_doc = {
        **descriptor,
        "neuron_reset_generation_ledger": {
            "byte_count": str(len(ledger_bytes)),
            "sha256": hashlib.sha256(ledger_bytes).hexdigest(),
        },
        **(desc_updates or {}),
    }
    inputs = _replace_input(
        inputs, "initialization_record", _write(work_dir, "init-record.json", init_bytes)
    )
    inputs = _replace_input(
        inputs, "neuron_reset_ledger", _write(work_dir, "ledger.json", ledger_bytes)
    )
    return _replace_input(
        inputs,
        "optimizer_state",
        _write(work_dir, "opt-state.json", rfc8785.dumps(cast(Any, desc_doc))),
    )


def _run_forward_cache(work_dir: Path, init_dir: Path, config: dict[str, Any]) -> None:
    work_dir.mkdir()
    params = _write(work_dir, "params.tpk", (init_dir / "outputs/params.tpk").read_bytes())
    inp, tgt = _step_inputs(work_dir, "", 0.25, 0.5)
    req = work_dir / "request.json"
    req.write_bytes(
        _protocol_request(
            f"fwd-{work_dir.name}",
            "forward",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **params},
                {"name": "input", **_TPK, **inp},
                {"name": "target", **_TPK, **tgt},
            ],
            expected_outputs=[
                {"name": "output", "path": "outputs/output.tpk", **_TPK},
                {"name": "loss", "path": "outputs/loss.tpk", **_TPK},
                {"name": "activation_cache", "path": "outputs/cache.tpk", **_TPK},
            ],
        )
    )
    rc, rep = _run_protocol("forward", req, work_dir / "outputs/report.json")
    assert rc == 0 and rep["status"] == "success", rep


def _run_later_backward(
    work_dir: Path, config: dict[str, Any], param_bytes: bytes, step1_dir: Path
) -> None:
    work_dir.mkdir()
    params = _write(work_dir, "params.tpk", param_bytes)
    inp, tgt = _step_inputs(work_dir, "", 0.25, 0.5)
    state_rep = _write(
        work_dir, "state-report.json", (step1_dir / "outputs/report.json").read_bytes()
    )
    req = work_dir / "request.json"
    req.write_bytes(
        _protocol_request(
            f"bwd-{work_dir.name}",
            "backward",
            configuration=config,
            inputs=[
                {"name": "parameters", **_TPK, **params},
                {"name": "input", **_TPK, **inp},
                {"name": "target", **_TPK, **tgt},
                {"name": "parameter_state_report", **_JSON_PROTOCOL, **state_rep},
            ],
            expected_outputs=[
                {"name": "backward_output", "path": "outputs/backward-output.tpk", **_TPK},
                {"name": "gradient_snapshot", "path": "outputs/gradients.tpk", **_TPK},
            ],
        )
    )
    rc, rep = _run_protocol("backward", req, work_dir / "outputs/report.json")
    assert rc == 0 and rep["status"] == "success", rep


def _chained_state_inputs(
    work_dir: Path,
    init_a: Path,
    step1_dir: Path,
    *,
    param_bytes: bytes,
    include_report: bool,
) -> list[dict[str, str]]:
    specs = [
        ("parameters", "params.tpk", _TPK, param_bytes),
        (
            "optimizer_state",
            "opt-state.json",
            _JSON_STATE,
            (step1_dir / "outputs/next-opt-state.json").read_bytes(),
        ),
        (
            "optimizer_state_tensorpack",
            "opt-state.tpk",
            _TPK,
            (step1_dir / "outputs/next-opt-state.tpk").read_bytes(),
        ),
        (
            "neuron_reset_ledger",
            "ledger.json",
            _JSON_STATE,
            (step1_dir / "outputs/next-ledger.json").read_bytes(),
        ),
        (
            "initialization_record",
            "init-record.json",
            _JSON_INIT,
            (init_a / "outputs/init-record.json").read_bytes(),
        ),
        ("freeze_selection", "freeze.json", _JSON_PROTOCOL, _EMPTY_FREEZE),
    ]
    if include_report:
        specs.append(
            (
                "parameter_state_report",
                "state-report.json",
                _JSON_PROTOCOL,
                (step1_dir / "outputs/report.json").read_bytes(),
            )
        )
    return [
        {"name": role, **fmt, **_write(work_dir, fname, blob)} for role, fname, fmt, blob in specs
    ]


def test_should_refuse_each_initial_join_mismatch_when_step_runs(tmp_path: Path) -> None:
    # Given: seed A and seed B inits with isolated mutations for each initial-state check.
    init_a = _run_init_fixture(tmp_path, name="init_a", seed="0x0000000000000042")
    init_b = _run_init_fixture(tmp_path, name="init_b", seed="0x0000000000000099")
    config = _small_config(with_loss=True, with_optimizer=True)
    init_doc = json.loads((init_a / "outputs/init-record.json").read_text(encoding="utf-8"))
    wrong_gen = _flip_hex(str(init_doc["parameter_generation_id"]))
    bad_param_ref = {
        **init_doc["parameter_tensorpack"],
        "sha256": _flip_hex(str(init_doc["parameter_tensorpack"]["sha256"])),
    }
    bad_state_ref = {
        **init_doc["initial_state_tensorpack_or_null"],
        "sha256": _flip_hex(str(init_doc["initial_state_tensorpack_or_null"]["sha256"])),
    }
    swap_dir = tmp_path / "swap_params"
    swap_dir.mkdir()
    swap_inputs, _ = _state_inputs(init_a, swap_dir)
    swap_inputs = _replace_input(
        swap_inputs,
        "parameters",
        _write(swap_dir, "params.tpk", (init_b / "outputs/params.tpk").read_bytes()),
    )
    cases = [
        (
            tmp_path / "desc_wrong_gen",
            _rewrite_initial_lineage(
                tmp_path / "desc_wrong_gen",
                init_a,
                desc_updates={"parameter_generation_id": wrong_gen},
            ),
            "optimizer_state parameter_generation_id differs from initialization_record",
        ),
        (
            tmp_path / "both_wrong_gen",
            _rewrite_initial_lineage(
                tmp_path / "both_wrong_gen",
                init_a,
                init_updates={"parameter_generation_id": wrong_gen},
                desc_updates={"parameter_generation_id": wrong_gen},
            ),
            "optimizer_state parameter_generation_id differs from parameter bytes fingerprint",
        ),
        (
            swap_dir,
            swap_inputs,
            "optimizer_state parameter_generation_id differs from parameter bytes fingerprint",
        ),
        (
            tmp_path / "bad_param_ref",
            _rewrite_initial_lineage(
                tmp_path / "bad_param_ref",
                init_a,
                init_updates={"parameter_tensorpack": bad_param_ref},
            ),
            "parameters artifact differs from initialization_record",
        ),
        (
            tmp_path / "bad_state_ref",
            _rewrite_initial_lineage(
                tmp_path / "bad_state_ref",
                init_a,
                init_updates={"initial_state_tensorpack_or_null": bad_state_ref},
            ),
            "optimizer_state_tensorpack differs from initialization_record",
        ),
    ]

    # When: running each isolated initial-join mismatch against train-step.
    results = [
        (work_dir, expected_msg, *_run_step_request(work_dir, f"step-{work_dir.name}", config, inp))
        for work_dir, inp, expected_msg in cases
    ]

    # Then: each isolated mismatch trips its own refusal with exit 2 and no next outputs.
    for work_dir, expected_msg, rc, report in results:
        _assert_exit2(rc, report, expected_msg)
        assert not (work_dir / "outputs/next-params.tpk").exists()


def test_should_refuse_cache_parameter_fingerprint_and_generation_when_backward_runs(
    tmp_path: Path,
) -> None:
    # Given: valid seed A and seed B forward caches plus isolated fingerprint/generation mutations.
    init_a = _run_init_fixture(tmp_path, name="init_a", seed="0x0000000000000042")
    init_b = _run_init_fixture(tmp_path, name="init_b", seed="0x0000000000000099")
    config = _small_config(with_loss=True, with_optimizer=False)
    fwd_a, fwd_b = tmp_path / "fwd_a", tmp_path / "fwd_b"
    _run_forward_cache(fwd_a, init_a, config)
    _run_forward_cache(fwd_b, init_b, config)
    params_a = (init_a / "outputs/params.tpk").read_bytes()
    cache_a = (fwd_a / "outputs/cache.tpk").read_bytes()
    rep_a_doc = json.loads((fwd_a / "outputs/report.json").read_text(encoding="utf-8"))
    bad_fp_doc = copy.deepcopy(rep_a_doc)
    bad_fp_doc["provenance"]["snapshots"][0]["parameter_fingerprint_sha256"] = _flip_hex(
        str(bad_fp_doc["provenance"]["snapshots"][0]["parameter_fingerprint_sha256"])
    )
    bad_gen_doc = copy.deepcopy(rep_a_doc)
    bad_gen_doc["provenance"]["snapshots"][0]["parameter_generation_id"] = _flip_hex(
        str(bad_gen_doc["provenance"]["snapshots"][0]["parameter_generation_id"])
    )
    cases = [
        (
            tmp_path / "bfc_other_params",
            (fwd_b / "outputs/cache.tpk").read_bytes(),
            (fwd_b / "outputs/report.json").read_bytes(),
            "cache producer parameters differ from supplied parameters",
        ),
        (
            tmp_path / "bfc_bad_fp",
            cache_a,
            rfc8785.dumps(cast(Any, bad_fp_doc)),
            "cache parameter fingerprint differs from supplied parameters",
        ),
        (
            tmp_path / "bfc_bad_gen",
            cache_a,
            rfc8785.dumps(cast(Any, bad_gen_doc)),
            "cache parameter generation differs from parameter authority",
        ),
    ]

    # When: running backward-from-cache against each isolated cache mismatch.
    results = [
        (
            work_dir,
            expected_msg,
            *_run_cache_backward_request(work_dir, config, params_a, cache_bytes, rep_bytes),
        )
        for work_dir, cache_bytes, rep_bytes, expected_msg in cases
    ]

    # Then: each cache check trips its own exit-2 refusal and publishes no gradients.
    for work_dir, expected_msg, rc, report in results:
        _assert_exit2(rc, report, expected_msg)
        assert not (work_dir / "outputs/gradients.tpk").exists()


def test_should_refuse_compatibility_and_gradient_mismatches_when_protocol_runs(
    tmp_path: Path,
) -> None:
    # Given: seed A state (beta_one=0.9), a beta_one=0.875 config, and seed B gradients.
    init_a = _run_init_fixture(tmp_path, name="init_a", seed="0x0000000000000042")
    init_b = _run_init_fixture(tmp_path, name="init_b", seed="0x0000000000000099")
    base_config = _small_config(with_loss=True, with_optimizer=True)
    mismatch_config = copy.deepcopy(base_config)
    mismatch_config["optimizer_configuration"]["beta_one"] = 0.875
    compat_dir, apply_dir = tmp_path / "compat_bad", tmp_path / "apply_wrong_grad"
    compat_dir.mkdir()
    apply_dir.mkdir()
    compat_inputs, _ = _state_inputs(init_a, compat_dir)
    apply_inputs, _ = _state_inputs(init_a, apply_dir)
    bwd_b = tmp_path / "bwd_b"
    bwd_rc, bwd_rep = _run_backward_request(
        bwd_b, "bwd-b-grad", base_config, (init_b / "outputs/params.tpk").read_bytes()
    )
    assert bwd_rc == 0 and bwd_rep["status"] == "success", bwd_rep

    # When: running train-step with incompatible beta_one and apply-optimizer with seed B gradients.
    compat_rc, compat_report = _run_step_request(
        compat_dir, "step-compat-bad", mismatch_config, compat_inputs
    )
    apply_rc, apply_report = _run_apply_request(
        apply_dir, "apply-wrong-grad", base_config, apply_inputs, bwd_b
    )

    # Then: both fail closed with exit 2 and publish no next-state artifacts.
    _assert_exit2(compat_rc, compat_report, "optimizer_state compatibility digest differs")
    _assert_exit2(apply_rc, apply_report, "gradient producer artifacts differ")
    assert not (compat_dir / "outputs/next-params.tpk").exists()
    assert not (apply_dir / "outputs/next-params.tpk").exists()


def test_should_chain_state_and_apply_later_state_without_extra_report_when_running(
    tmp_path: Path,
) -> None:
    # Given: committed step-1 state (gen1, update 1), a gen1 backward report, and seed B params.
    init_a = _run_init_fixture(tmp_path, name="init_a", seed="0x0000000000000042")
    init_b = _run_init_fixture(tmp_path, name="init_b", seed="0x0000000000000099")
    config = _small_config(with_loss=True, with_optimizer=True)
    step1_dir = tmp_path / "step1"
    step1_dir.mkdir()
    step1_inputs, desc0 = _state_inputs(init_a, step1_dir)
    s1_rc, s1_report = _run_step_request(step1_dir, "step-1", config, step1_inputs)
    assert s1_rc == 0 and s1_report["status"] == "success", s1_report
    cfg_sha = _config_sha256(config)
    gen1 = _expected_generation_id(str(desc0["parameter_generation_id"]), cfg_sha, 1)
    gen2 = _expected_generation_id(gen1, cfg_sha, 2)
    step1_params = (step1_dir / "outputs/next-params.tpk").read_bytes()
    bwd_g1 = tmp_path / "bwd_gen1"
    _run_later_backward(bwd_g1, config, step1_params, step1_dir)
    step2_ok, step2_bad, apply_g1 = (
        tmp_path / "step2_ok",
        tmp_path / "step2_bad",
        tmp_path / "apply_g1",
    )
    for directory in (step2_ok, step2_bad, apply_g1):
        directory.mkdir()

    # When: chaining train-step, running later-state apply-optimizer without parameter_state_report,
    # and running chained train-step with swapped seed B parameters.
    ok_rc, ok_report = _run_step_request(
        step2_ok,
        "step-2-ok",
        config,
        _chained_state_inputs(
            step2_ok, init_a, step1_dir, param_bytes=step1_params, include_report=True
        ),
    )
    apply_rc, apply_report = _run_apply_request(
        apply_g1,
        "apply-later-state",
        config,
        _chained_state_inputs(
            apply_g1, init_a, step1_dir, param_bytes=step1_params, include_report=False
        ),
        bwd_g1,
    )
    bad_rc, bad_report = _run_step_request(
        step2_bad,
        "step-2-bad",
        config,
        _chained_state_inputs(
            step2_bad,
            init_a,
            step1_dir,
            param_bytes=(init_b / "outputs/params.tpk").read_bytes(),
            include_report=True,
        ),
    )

    # Then: chained step and later-state apply both advance gen1 -> gen2; swapped params refuse.
    for rc, rep in ((ok_rc, ok_report), (apply_rc, apply_report)):
        assert rc == 0 and rep["status"] == "success", rep
        assert rep["provenance"]["update_evidence"]["before"]["parameter_generation_id"] == gen1
        assert rep["provenance"]["update_evidence"]["before"]["update_count"] == "1"
        assert rep["provenance"]["update_evidence"]["after"]["parameter_generation_id"] == gen2
        assert rep["provenance"]["update_evidence"]["after"]["update_count"] == "2"
    _assert_exit2(bad_rc, bad_report, "producer next-state output differs")
    assert not (step2_bad / "outputs/next-params.tpk").exists()
