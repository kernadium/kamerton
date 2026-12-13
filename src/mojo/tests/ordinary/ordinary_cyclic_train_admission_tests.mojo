"""Cyclic train_sequence_control grammar, boundary, and step-inventory refusal tests."""

from std.collections import List
from std.testing import TestSuite, assert_equal

from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.train.train_preparation import prepare_train_artifacts
from kamerton_mojo.runner.train.train_request import (
    TrainAdmissionSurface,
    TrainSequenceMode,
    admit_train,
    ordinal_text,
)
from kamerton_mojo.runner.train.train_sequence_control import (
    train_sequence_step_count,
)
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.ordinary.ordinary_cyclic_train_assertions_support import (
    open_staged_cpu_train_session,
)
from tests.ordinary.ordinary_cyclic_train_pipe_support import (
    probe_train_control_preflight,
)
from tests.ordinary.ordinary_cyclic_train_test_support import (
    CyclicTrainRecipe,
    ascii_bytes,
    build_cyclic_train_fixture,
    build_duplicate_pair_cyclic_fixture,
    build_unrolled_train_fixture,
    cyclic_control_json,
    reparse_canonical_request,
)


def _control_inputs(document: String) raises -> List[RunnerInputPayload]:
    var bytes = ascii_bytes(document)
    var ref_art = ArtifactReference(
        "train_sequence_control",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "train-sequence-control.json",
        String(len(bytes)),
        _hash(bytes),
    )
    var out = List[RunnerInputPayload]()
    out.append(RunnerInputPayload(ref_art, bytes^))
    return out^


def _assert_control_refused(
    document: String,
    pair_count: Int,
    expected_reason: String,
) raises:
    var inputs = _control_inputs(document)
    var code = Int32(0)
    var message = String("")
    try:
        _ = train_sequence_step_count(inputs=inputs, pair_count=pair_count)
    except error:
        code = error.exit_code()
        message = error.message()
    assert_equal(code, Int32(2), document)
    assert_equal(message, expected_reason, document)


def _assert_admit_train_refused(
    request: EngineRequest,
    surface: TrainAdmissionSurface,
    expected_reason: String,
    tag: String,
) raises:
    var code = Int32(0)
    var message = String("")
    try:
        _ = admit_train(request, surface)
    except error:
        code = error.exit_code()
        message = error.message()
    assert_equal(code, Int32(2), tag + ":" + message)
    assert_equal(message, expected_reason, tag)


def test_should_refuse_train_sequence_control_when_json_or_step_count_is_invalid() raises:
    # Given: Duplicate-key, noncanonical, schema-mismatch, boolean, fractional, and OOB controls.
    var cases: List[Tuple[String, Int, String]] = [
        (
            '{"schema":"kamerton.train-sequence-control/v1","schema":"kamerton.train-sequence-control/v1","step_count":2}',
            2,
            "invalid_train_sequence_control",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":2,"step_count":2}',
            2,
            "invalid_train_sequence_control",
        ),
        (
            '{"step_count":2,"schema":"kamerton.train-sequence-control/v1"}',
            2,
            "train_sequence_control_not_canonical",
        ),
        (
            '{"schema": "kamerton.train-sequence-control/v1","step_count":2}',
            2,
            "train_sequence_control_not_canonical",
        ),
        (
            '{"extra":1,"schema":"kamerton.train-sequence-control/v1","step_count":2}',
            2,
            "invalid_train_sequence_control",
        ),
        (
            '{"schema":"kamerton.forward-sequence-control/v1","step_count":2}',
            2,
            "train_sequence_control_schema_mismatch",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":true}',
            1,
            "train_sequence_control_count_must_be_integer",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":false}',
            1,
            "train_sequence_control_count_must_be_integer",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":1.5}',
            1,
            "train_sequence_control_count_invalid",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":-1}',
            1,
            "train_sequence_control_count_invalid",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":0}',
            1,
            "train_sequence_control_count_outside_bounds",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":1}',
            2,
            "train_sequence_control_count_outside_bounds",
        ),
        (
            '{"schema":"kamerton.train-sequence-control/v1","step_count":2147483648}',
            2,
            "train_sequence_control_count_outside_bounds",
        ),
    ]
    # When: Each malformed control payload is parsed by train_sequence_step_count.
    var verified = 0
    for entry in cases:
        _assert_control_refused(entry[0], entry[1], entry[2])
        verified += 1
    # Then: Every mutation refused with exit code 2 and its exact refusal reason.
    assert_equal(verified, len(cases))


def _request_with_2046_pairs(base: EngineRequest) raises -> EngineRequest:
    var out = base.copy()
    var zero_sha = _hash(ascii_bytes("x"))
    for idx in range(2, 2046):
        var sp = ordinal_text(idx)
        out._inputs.append(
            ArtifactReference(
                "step_" + sp + "_input",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "in-" + sp + ".stpk",
                "16",
                _hash(ascii_bytes("p" + sp)),
            )
        )
        out._inputs.append(
            ArtifactReference(
                "step_" + sp + "_target",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "tg-" + sp + ".stpk",
                "16",
                zero_sha,
            )
        )
    return out^


def _replace_control_reference(
    base: EngineRequest,
    media_type: String,
    byte_count: String,
    digest: String,
) -> EngineRequest:
    var out = base.copy()
    for idx in range(len(out._inputs)):
        if out._inputs[idx].name() == "train_sequence_control":
            var old_ref = out._inputs[idx]
            out._inputs[idx] = ArtifactReference(
                old_ref.name(),
                old_ref.contract_id(),
                media_type,
                old_ref.path(),
                byte_count,
                digest,
            )
    return out^


def _request_with_duplicate_control(
    base: EngineRequest, ctrl_bytes: List[UInt8]
) raises -> EngineRequest:
    var out = base.copy()
    out._inputs.append(
        ArtifactReference(
            "train_sequence_control",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "train-sequence-control-dup.json",
            String(len(ctrl_bytes)),
            _hash(ctrl_bytes),
        )
    )
    return out^


def test_should_refuse_cyclic_train_when_one_shot_duplicate_oversized_format_or_over_pair_bound() raises:
    # Given: One-shot, dup pair, oversized 4097B, bad format, absent/dup control, and 2046 pairs.
    var one_shot = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(5),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var dup = build_duplicate_pair_cyclic_fixture(
        "fp32", cyclic_control_json(4)
    )
    var oversized_req = _replace_control_reference(
        one_shot.request, "application/json", "4097", _hash(ascii_bytes("{}"))
    )
    var ctrl_bytes = ascii_bytes(cyclic_control_json(5))
    var bad_fmt_req = _replace_control_reference(
        one_shot.request,
        "text/plain",
        String(len(ctrl_bytes)),
        _hash(ctrl_bytes),
    )
    var non_cyclic_req = build_unrolled_train_fixture(
        "fp32", 2, 2, CyclicTrainRecipe.adamw32_mse, ExecutionTarget.cpu()
    ).request.copy()
    var dup_ctrl = _request_with_duplicate_control(one_shot.request, ctrl_bytes)
    var too_many = _request_with_2046_pairs(one_shot.request)
    # When: Admitting each invalid boundary variant through shipping entrypoints.
    var one_shot_code = Int32(0)
    var one_shot_msg = String("")
    try:
        _ = prepare_train_artifacts(one_shot.request, one_shot.inputs)
    except error:
        one_shot_code = error.exit_code()
        one_shot_msg = error.message()
    var oversized_code, oversized_msg = probe_train_control_preflight(
        "oversized-4097", oversized_req, ascii_bytes("{}"), 5
    )
    var bad_fmt_code, bad_fmt_msg = probe_train_control_preflight(
        "bad-ctrl-fmt", bad_fmt_req, ctrl_bytes, 5
    )
    var session_contiguous_mode: TrainSequenceMode
    var session_contiguous_has_ctrl: Bool
    try:
        var cont_adm = admit_train(
            non_cyclic_req, TrainAdmissionSurface.session
        )
        session_contiguous_mode = cont_adm.mode
        session_contiguous_has_ctrl = Bool(cont_adm.control_reference)
    except error:
        raise Error("session_contiguous_admit_failed:" + error.message())
    # Then: Every boundary case refuses with exact exit code 2 and exact refusal identifier.
    assert_equal(one_shot_code, Int32(2))
    assert_equal(
        one_shot_msg, "train_sequence_control_requires_ordinary_session"
    )
    _assert_admit_train_refused(
        dup.request,
        TrainAdmissionSurface.session,
        "cyclic_train_pairs_must_be_distinct",
        "dup_pair",
    )
    assert_equal(oversized_code, Int32(2))
    assert_equal(oversized_msg, "sequence_control_byte_count_exceeds_bound")
    assert_equal(bad_fmt_code, Int32(2))
    assert_equal(bad_fmt_msg, "train_sequence_control_format_mismatch")
    assert_equal(session_contiguous_mode == TrainSequenceMode.contiguous, True)
    assert_equal(session_contiguous_has_ctrl, False)
    _assert_admit_train_refused(
        dup_ctrl,
        TrainAdmissionSurface.session,
        "duplicate_train_sequence_control",
        "dup_ctrl",
    )
    _assert_admit_train_refused(
        too_many,
        TrainAdmissionSurface.session,
        "cyclic_train_pair_count_exceeds_bound",
        "too_many",
    )


def _without_role(base: EngineRequest, drop_role: String) -> EngineRequest:
    var out = base.copy()
    var kept = List[ArtifactReference]()
    for reference in base.inputs():
        if reference.name() != drop_role:
            kept.append(reference)
    out._inputs = kept^
    return out^


def _rename_role(
    base: EngineRequest, old_role: String, new_role: String
) -> EngineRequest:
    var out = base.copy()
    for idx in range(len(out._inputs)):
        if out._inputs[idx].name() == old_role:
            var old_ref = out._inputs[idx]
            out._inputs[idx] = ArtifactReference(
                new_role,
                old_ref.contract_id(),
                old_ref.media_type(),
                old_ref.path(),
                old_ref.byte_count(),
                old_ref.sha256(),
            )
    return out^


def test_should_refuse_train_step_inventory_when_unpaired_noncontiguous_or_duplicated() raises:
    # Given: Valid K=2 contiguous and cyclic requests mutated for every step-role violation.
    var cyclic = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(4),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    ).request.copy()
    var contiguous = build_unrolled_train_fixture(
        "fp32", 2, 2, CyclicTrainRecipe.adamw32_mse, ExecutionTarget.cpu()
    ).request.copy()
    # When: Admitting unpaired, noncontiguous, dup input, and dup target on both surfaces.
    var verified = 0
    for pair in [
        (cyclic.copy(), TrainAdmissionSurface.session),
        (contiguous.copy(), TrainAdmissionSurface.one_shot),
    ]:
        ref base_req = pair[0]
        var surface = pair[1]
        _assert_admit_train_refused(
            _without_role(base_req, "step_00000001_target"),
            surface,
            "train_requires_nonempty_complete_pairs",
            "unpaired",
        )
        var gap = _rename_role(
            _rename_role(
                base_req, "step_00000001_input", "step_00000002_input"
            ),
            "step_00000001_target",
            "step_00000002_target",
        )
        _assert_admit_train_refused(
            gap,
            surface,
            "train_step_ordinals_must_be_contiguous_from_zero",
            "noncontiguous",
        )
        _assert_admit_train_refused(
            _rename_role(
                base_req, "step_00000001_input", "step_00000000_input"
            ),
            surface,
            "duplicate_train_step_input",
            "dup_input",
        )
        _assert_admit_train_refused(
            _rename_role(
                base_req, "step_00000001_target", "step_00000000_target"
            ),
            surface,
            "duplicate_train_step_target",
            "dup_target",
        )
        verified += 4
    # Then: All eight step-inventory refusals exit with code 2 and exact identifiers.
    assert_equal(verified, 8)


def test_should_refuse_cyclic_train_before_ready_when_second_pair_tensorpack_is_corrupt() raises:
    # Given: A K=2 cyclic fixture whose pair 1 input carries corrupt non-TensorPack bytes.
    var bad = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(4),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var bogus = ascii_bytes("not-a-tensorpack")
    for idx in range(len(bad.inputs)):
        if bad.inputs[idx].reference().name() == "step_00000001_input":
            var ref_old = bad.inputs[idx].reference()
            var ref_new = ArtifactReference(
                ref_old.name(),
                ref_old.contract_id(),
                ref_old.media_type(),
                ref_old.path(),
                String(len(bogus)),
                _hash(bogus),
            )
            bad.inputs[idx] = RunnerInputPayload(ref_new, bogus.copy())
            for r_idx in range(len(bad.request._inputs)):
                if bad.request._inputs[r_idx].name() == "step_00000001_input":
                    bad.request._inputs[r_idx] = ref_new
    bad.request = reparse_canonical_request(bad.request)
    # When: Shipping open_staged_cpu_train_session pre-decodes all K pairs once before READY.
    var code = Int32(0)
    var msg = String("")
    try:
        _ = open_staged_cpu_train_session[DType.float32](
            "corrupt-pair1", bad, 4
        )
    except error:
        code = error.exit_code()
        msg = error.message()
    # Then: Pair 1 corruption is caught during preparation (before any RUN) as I/O4.
    assert_equal(code, Int32(4), msg)
    assert_equal(msg, "invalid_tensorpack_artifact")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
