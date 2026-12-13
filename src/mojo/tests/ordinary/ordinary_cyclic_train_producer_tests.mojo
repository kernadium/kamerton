"""Cyclic train-session UInt64 overflow guard and producer-chain tamper refusal tests."""

from std.collections import List
from std.testing import TestSuite, assert_equal

from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    admit_parameter_producer,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    OutputDeclaration,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    hash_tensor_pack,
    read_tensor_pack,
    write_tensor_pack,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
    _add,
)
from tests.max_gpu.native.max_gpu_native_train_support import (
    _append_train_output_declarations,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.ordinary.ordinary_cyclic_train_assertions_support import (
    build_cyclic_report_bytes,
    make_producer_check_inputs,
    open_staged_cpu_train_session,
    parse_test_report,
)
from tests.ordinary.ordinary_cyclic_train_test_support import (
    CyclicTrainRecipe,
    ascii_bytes,
    build_cyclic_train_fixture,
    cyclic_control_json,
    reparse_canonical_request,
)


@fieldwise_init
struct _CyclicProducerSample(Movable):
    var fixture: _NativeArtifactFixture
    var outputs: List[List[UInt8]]
    var report_text: String


def _run_cyclic_sample(
    tag: String, steps_to_run: Int
) raises -> _CyclicProducerSample:
    var cyclic = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(5),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var art: PreparedGraphArtifacts
    try:
        var session = open_staged_cpu_train_session[DType.float32](
            tag, cyclic, 5
        )
        _ = session.run(cyclic.request, steps_to_run)
        art = session.finish(cyclic.request)
    except error:
        raise Error("cyclic_producer_sample_failed:" + error.message())
    var outputs = List[List[UInt8]]()
    for item in art.outputs():
        outputs.append(item.bytes())
    var report_bytes = build_cyclic_report_bytes(cyclic.request, art)
    return _CyclicProducerSample(
        cyclic^, outputs^, String(from_utf8=report_bytes)
    )


def _rewrite_update_count_tensorpack(
    pack_bytes: List[UInt8], new_count: UInt64
) raises -> List[UInt8]:
    var budget = ResourceBudget(UInt64.MAX, 1024, UInt64.MAX)
    var updated = List[TensorRecord]()
    var replaced = False
    var result: List[UInt8]
    try:
        var pack = read_tensor_pack(
            pack_bytes, hash_tensor_pack(pack_bytes), budget
        )
        var records = pack.records()
        for idx in range(len(records)):
            ref rec = records[idx]
            if rec.name() == "optimizer_state.update_count":
                var le = List[UInt8](capacity=8)
                for shift in range(8):
                    le.append(UInt8((new_count >> UInt64(shift * 8)) & 0xFF))
                updated.append(
                    TensorRecord(
                        rec.name(), rec.element_data_type(), rec.shape(), le
                    )
                )
                replaced = True
            else:
                updated.append(rec.copy())
        result = write_tensor_pack(updated, budget)
    except _:
        raise Error("rewrite_update_count_pack_failed")
    if not replaced:
        raise Error("update_count_record_missing")
    return result^


@fieldwise_init
struct _RewrittenNearMaxState(Movable):
    var outputs: List[List[UInt8]]
    var report_text: String


def _rewrite_near_max_checkpoint(
    sample: _CyclicProducerSample,
) raises -> _RewrittenNearMaxState:
    var target_count = UInt64.MAX - UInt64(2)
    var prev_count = UInt64.MAX - UInt64(3)
    var out_decls = sample.fixture.request.expected_outputs()
    var pack_idx = -1
    var opt_idx = -1
    for idx in range(len(out_decls)):
        if out_decls[idx].name() == "next_optimizer_state_tensorpack":
            pack_idx = idx
        elif out_decls[idx].name() == "next_optimizer_state":
            opt_idx = idx
    var old_pack = sample.outputs[pack_idx].copy()
    var old_opt = sample.outputs[opt_idx].copy()
    var new_pack = _rewrite_update_count_tensorpack(old_pack, target_count)
    var old_pack_sha = _hash(old_pack)
    var new_pack_sha = _hash(new_pack)
    var new_opt = ascii_bytes(
        String(from_utf8=old_opt).replace(old_pack_sha, new_pack_sha)
    )
    var new_report_text = (
        sample.report_text.replace(old_pack_sha, new_pack_sha)
        .replace(_hash(old_opt), _hash(new_opt))
        .replace(
            '"update_count":"0"',
            '"update_count":"' + String(prev_count) + '"',
        )
        .replace(
            '"update_count":"1"',
            '"update_count":"' + String(target_count) + '"',
        )
    )
    var rewritten = List[List[UInt8]]()
    for idx in range(len(sample.outputs)):
        if idx == pack_idx:
            rewritten.append(new_pack.copy())
        elif idx == opt_idx:
            rewritten.append(new_opt.copy())
        else:
            rewritten.append(sample.outputs[idx].copy())
    return _RewrittenNearMaxState(rewritten^, new_report_text)


def _build_near_u64_max_cyclic_fixture(
    sample: _CyclicProducerSample,
    step_count: Int,
) raises -> _NativeArtifactFixture:
    """Resume from a 1-step checkpoint rewritten to UInt64.MAX - 2 (K=2)."""
    var rewritten = _rewrite_near_max_checkpoint(sample)
    var out_decls = sample.fixture.request.expected_outputs()
    var request = sample.fixture.request.copy()
    request._request_id = "cyclic-u64-overflow-resume"
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var inputs = List[RunnerInputPayload]()
    for idx in range(len(out_decls)):
        var role = String(out_decls[idx].name()[byte=5:])
        _add(
            request,
            inputs,
            role,
            rewritten.outputs[idx],
            out_decls[idx].contract_id(),
            out_decls[idx].media_type(),
        )
    for idx in range(len(sample.fixture.inputs)):
        ref item = sample.fixture.inputs[idx]
        var name = item.reference().name()
        if name != "train_sequence_control" and not (
            name == "parameters"
            or name == "optimizer_state"
            or name == "optimizer_state_tensorpack"
            or name == "neuron_reset_ledger"
        ):
            _add(
                request,
                inputs,
                name,
                item.bytes(),
                item.reference().contract_id(),
                item.reference().media_type(),
            )
    _add(
        request,
        inputs,
        "parameter_state_report",
        ascii_bytes(rewritten.report_text),
        "kamerton:engine_protocol:1.0",
        "application/json",
    )
    _add(
        request,
        inputs,
        "train_sequence_control",
        ascii_bytes(cyclic_control_json(step_count)),
        "kamerton:engine_protocol:1.0",
        "application/json",
    )
    _append_train_output_declarations(request)
    return _NativeArtifactFixture(reparse_canonical_request(request), inputs^)


def test_should_refuse_cyclic_train_before_ready_when_update_count_would_overflow_uint64() raises:
    # Given: A K=2 resumed cyclic checkpoint at update_count = UInt64.MAX - 2.
    var s1 = _run_cyclic_sample("u64-seed", 1)
    var overflow_fix = _build_near_u64_max_cyclic_fixture(s1, 3)
    var exact_max_fix = _build_near_u64_max_cyclic_fixture(s1, 2)
    # When: Opening L=3 (overflows UInt64, even though +K=2 fits) vs L=2 (exact UInt64.MAX).
    var overflow_code = Int32(0)
    var overflow_msg = String("")
    try:
        _ = open_staged_cpu_train_session[DType.float32](
            "u64-overflow-l3", overflow_fix, 3
        )
    except error:
        overflow_code = error.exit_code()
        overflow_msg = error.message()
    var admitted_max: Bool
    try:
        var session = open_staged_cpu_train_session[DType.float32](
            "u64-exact-l2", exact_max_fix, 2
        )
        admitted_max = session._train.work_limit() == 2
    except error:
        raise Error("u64_exact_max_refused:" + error.message())
    # Then: L=3 refuses before READY with exit 2 and exact guard reason; L=2 admits cleanly.
    assert_equal(overflow_code, Int32(2), overflow_msg)
    assert_equal(overflow_msg, "train_update_count_would_overflow_uint64")
    assert_equal(admitted_max, True)


def _assert_producer_refused(
    next_params: List[UInt8],
    report_text: String,
    expected_reason: String,
) raises:
    var inputs = make_producer_check_inputs(
        next_params, ascii_bytes(report_text)
    )
    var code = Int32(0)
    var message = String("")
    try:
        _ = admit_parameter_producer(inputs)
    except error:
        code = error.exit_code()
        message = error.message()
    assert_equal(code, Int32(2), expected_reason + ":" + message)
    assert_equal(message, expected_reason)


def _extract_step_fields(
    report_text: String,
) raises -> Tuple[String, String, String, String]:
    var parsed = parse_test_report(ascii_bytes(report_text))
    var before_gen: String
    var incoming: String
    var outgoing: String
    var step_bytes: List[UInt8]
    try:
        before_gen = text(
            field(
                field(field(parsed.provenance, "update_evidence"), "before"),
                "parameter_generation_id",
            )
        )
        var step = array(field(parsed.provenance, "train_steps"))[0].copy()
        incoming = text(field(step, "incoming_parameter_generation_id"))
        outgoing = text(field(step, "outgoing_parameter_generation_id"))
        step_bytes = canonical(step)
    except error:
        raise Error("cyclic_extract_step_failed:" + error.message())
    return (before_gen, incoming, outgoing, String(from_utf8=step_bytes))


def _tamper_duplicate_pair_in_report(
    sample: _CyclicProducerSample,
) raises -> String:
    var in0_sha = String("")
    var tg0_sha = String("")
    var in1_sha = String("")
    var tg1_sha = String("")
    for idx in range(len(sample.fixture.inputs)):
        ref item = sample.fixture.inputs[idx]
        var name = item.reference().name()
        if name == "step_00000000_input":
            in0_sha = item.reference().sha256()
        elif name == "step_00000000_target":
            tg0_sha = item.reference().sha256()
        elif name == "step_00000001_input":
            in1_sha = item.reference().sha256()
        elif name == "step_00000001_target":
            tg1_sha = item.reference().sha256()
    return sample.report_text.replace(in1_sha, in0_sha).replace(
        tg1_sha, tg0_sha
    )


def _cyclic_producer_step_tamper_cases(
    s4: _CyclicProducerSample,
    s1: _CyclicProducerSample,
    before_gen: String,
    incoming4: String,
    outgoing4: String,
    step4_json: String,
) -> List[Tuple[List[UInt8], String, String]]:
    return [
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"step_ordinal":"00000001"', '"step_ordinal":"00000000"'
            ),
            "train_producer_step_generations_or_ordinals_not_contiguous",
        ),
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"incoming_parameter_generation_id":"' + incoming4 + '"',
                '"incoming_parameter_generation_id":"' + before_gen + '"',
            ),
            "train_producer_step_generations_or_ordinals_not_contiguous",
        ),
        (
            s1.outputs[0].copy(),
            s1.report_text.replace(
                '"incoming_parameter_generation_id":"' + before_gen + '"',
                '"incoming_parameter_generation_id":"' + incoming4 + '"',
            ),
            "train_producer_step_generations_or_ordinals_not_contiguous",
        ),
        (
            s4.outputs[0].copy(),
            s4.report_text.replace('"update_count":"4"', '"update_count":"0"'),
            "cyclic_train_producer_count_outside_bounds",
        ),
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"update_count":"4"', '"update_count":"2147483648"'
            ),
            "cyclic_train_producer_count_outside_bounds",
        ),
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"outgoing_parameter_generation_id":"' + outgoing4 + '"',
                '"outgoing_parameter_generation_id":"' + before_gen + '"',
            ),
            "train_producer_final_step_generation_differs_from_outer_after",
        ),
    ]


def _cyclic_producer_structure_tamper_cases(
    s4: _CyclicProducerSample,
    s1: _CyclicProducerSample,
    step4_json: String,
    step1_json: String,
) raises -> List[Tuple[List[UInt8], String, String]]:
    var dup_pair_report = _tamper_duplicate_pair_in_report(s4)
    return [
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"train_steps":[' + step4_json + "]", '"train_steps":[]'
            ),
            "cyclic_train_producer_requires_single_final_step",
        ),
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"train_steps":[' + step4_json + "]",
                '"train_steps":[' + step4_json + "," + step4_json + "]",
            ),
            "cyclic_train_producer_requires_single_final_step",
        ),
        (
            s4.outputs[0].copy(),
            dup_pair_report,
            "cyclic_train_pairs_must_be_distinct",
        ),
        (
            s4.outputs[0].copy(),
            s4.report_text.replace(
                '"media_type":"application/json","name":"train_sequence_control"',
                '"media_type":"text/plain","name":"train_sequence_control"',
            ),
            "train_sequence_control_format_mismatch",
        ),
        (
            s1.outputs[0].copy(),
            s1.report_text.replace(
                '"verb":"train"', '"verb":"apply-optimizer"'
            ).replace('"train_steps":[' + step1_json + "]", '"train_steps":[]'),
            "train_sequence_control_requires_train_producer",
        ),
    ]


def test_should_reject_cyclic_producer_report_when_tampered_on_nonzero_pair_or_non_train() raises:
    # Given: Valid cyclic producer reports ending on non-zero pair 1 (completed=4) and pair 0 (1).
    var s4 = _run_cyclic_sample("prod-s4", 4)
    var s1 = _run_cyclic_sample("prod-s1", 1)
    var before_gen, incoming4, outgoing4, step4_json = _extract_step_fields(
        s4.report_text
    )
    var _, _, _, step1_json = _extract_step_fields(s1.report_text)
    var step_cases = _cyclic_producer_step_tamper_cases(
        s4, s1, before_gen, incoming4, outgoing4, step4_json
    )
    var struct_cases = _cyclic_producer_structure_tamper_cases(
        s4, s1, step4_json, step1_json
    )
    # When: Admitting each tampered producer report through admit_parameter_producer.
    var checked = 0
    for idx in range(len(step_cases)):
        _assert_producer_refused(
            step_cases[idx][0], step_cases[idx][1], step_cases[idx][2]
        )
        checked += 1
    for idx in range(len(struct_cases)):
        _assert_producer_refused(
            struct_cases[idx][0], struct_cases[idx][1], struct_cases[idx][2]
        )
        checked += 1
    # Then: All eleven tampered producer reports refused with exit code 2 and exact messages.
    assert_equal(checked, 11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
