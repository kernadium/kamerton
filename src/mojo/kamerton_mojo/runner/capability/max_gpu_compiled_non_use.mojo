"""Bind immutable emitted/link evidence to actual current-image observations.

No source label, accepted compiler option, architecture name or caller Boolean
supplies a negative. This private artifact must retain actual decoded object
reports and closed link observations. Public registration is a separate gate.
"""

from std.ffi import external_call
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    MaxGpuActualLinkClosure,
    capture_max_gpu_link_closure,
    encode_max_gpu_link_closure,
)
from kamerton_mojo.runner.capability.max_gpu_link_authentication import (
    require_mapped_file_authentication,
)
from kamerton_mojo.runner.native.native_snapshot_context import (
    _embedded,
    _digest,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    closed,
    digest,
    field,
    text,
)


@fieldwise_init
struct MaxGpuCompiledNonUseEvidence(Movable):
    var receipt_bytes: List[UInt8]
    var current_link_bytes: List[UInt8]
    var failure_stage: Optional[String]

    def copy(self) -> Self:
        return Self(
            self.receipt_bytes.copy(),
            self.current_link_bytes.copy(),
            self.failure_stage,
        )


def max_compiled_route_candidate_artifacts() -> List[String]:
    # No current full-entry compiled-route candidate has been qualified.
    # Parser controls and an embedded caller-supplied receipt are not proof.
    # Current-image object/import/link qualification remains an explicit task;
    # until then every attempted admission below refuses without a false answer.
    return List[String]()


def _require_build_owned_candidate_receipt(
    bytes: List[UInt8],
) raises OperationFailure:
    # There is no admitted current candidate. Do not retain a vacuous lookup
    # loop or an unreachable build-ownership check pretending admission exists.
    # A future admission must restore BOTH independently reviewed candidate
    # qualification and equality with the immutable embedded build input.
    _ = bytes
    raise _io(
        "max_compiled_route_artifact_not_admitted_candidate: no current compiled-route candidate is qualified. "
        + "Complete current-image object/decode and closed-link qualification before adding build-owned evidence; caller receipts cannot supply it."
    )


def _has_bytes(bytes: List[UInt8], pattern: String) -> Bool:
    var needle = pattern.as_bytes()
    for start in range(len(bytes) - len(needle) + 1):
        var same = True
        for index in range(len(needle)):
            same = same and bytes[start + index] == needle[index]
        if same:
            return True
    return False


def _require_non_matrix_decode(report: String) raises OperationFailure:
    var bytes = List(report.as_bytes())
    if not _has_bytes(bytes, "Disassembly of section .text:"):
        raise _io(
            "max_compiled_decode_text_unavailable: the object has no decoded .text report. "
            + "Decode every consumed GPU object with the pinned toolchain and retain its complete output before retrying qualification."
        )
    for forbidden in [
        String("<unknown>"),
        String("error:"),
        String("v_wmma"),
        String("v_mfma"),
        String("v_smfmac"),
        String("v_mmac"),
    ]:
        if _has_bytes(bytes, forbidden):
            # A matrix instruction, incomplete decode or failed decoder is
            # not a qualified negative; it also does not prove a true route.
            raise _io(
                "max_compiled_route_non_matrix_decode_unresolved: matrix instructions or incomplete decoding block a non-use proof. "
                + "Inspect the complete current-object disassembly and resolve the route or decoder; do not replace it with a source label or infer execution."
            )


def _require_equal_list(
    actual: RunnerJsonValue, expected: RunnerJsonValue, role: String
) raises OperationFailure:
    if canonical(actual) != canonical(expected):
        raise _io("max_compiled_link_columns_mismatch:" + role)


def _require_non_matrix_host_imports(
    symbols: RunnerJsonValue,
    libraries: RunnerJsonValue,
) raises OperationFailure:
    # Conservative family-level refusal, including ABI-versioned symbols and
    # needed libraries without a selected entrypoint. A library/import is NOT
    # execution evidence and cannot establish a positive capability either.
    for columns in [symbols.copy(), libraries.copy()]:
        for value in array(columns):
            var name = List(text(value).as_bytes())
            for family in [
                String("hipblas"),
                String("hipBLAS"),
                String("rocblas"),
                String("cublas"),
                String("cblas_"),
                String("libblas"),
                String("openblas"),
                String("libblis"),
                String("mkl_"),
                String("libmkl"),
                String("sgemm"),
                String("dgemm"),
                String("hgemm"),
                String("bgemm"),
            ]:
                if _has_bytes(name, family):
                    raise _io(
                        "max_compiled_vendor_matrix_reference_unresolved: a vendor matrix symbol or needed library remains in the current link closure. "
                        + "Resolve that dependency and recheck all current object/import/library columns before claiming non-use; a reference alone does not prove execution. Non-use evidence integrity is non-waivable: do not delete observed columns or supply a caller receipt; retain NoEvidence until the dependency is resolved and qualification is reviewed."
                    )


def _require_file_catalog(
    actual: RunnerJsonValue, expected: RunnerJsonValue, virtual: Bool
) raises OperationFailure:
    var observed = array(actual)
    var retained = array(expected)
    if len(observed) != len(retained):
        raise _io("max_compiled_loaded_image_denominator_mismatch")
    var key = String("loader_name") if virtual else String("path")
    var hash_key = String(
        "readable_load_segment_sha256"
    ) if virtual else String("sha256")
    for index in range(len(observed)):
        closed(observed[index], ["byte_count", key, hash_key])
        var name = text(field(observed[index], key))
        for earlier in range(index):
            if text(field(observed[earlier], key)) == name:
                raise _io("max_compiled_loaded_image_identity_ambiguous")
        var matches = 0
        for retained_index in range(len(retained)):
            ref row = retained[retained_index]
            closed(row, ["byte_count", key, hash_key])
            _ = digest(field(row, hash_key))
            if text(field(row, key)) == name:
                matches += 1
                if canonical(row) != canonical(observed[index]):
                    raise _io("max_compiled_loaded_image_identity_mismatch")
        if matches != 1:
            raise _io("max_compiled_loaded_image_identity_ambiguous")


def _require_consumed_objects(
    actual: RunnerJsonValue, expected: RunnerJsonValue
) raises OperationFailure:
    var observed = array(actual)
    var retained = array(expected)
    if len(observed) == 0 or len(observed) != len(retained):
        raise _io("max_compiled_gpu_object_denominator_mismatch")
    for index in range(len(observed)):
        closed(observed[index], ["byte_count", "offset", "sha256"])
        var sha = digest(field(observed[index], "sha256"))
        var matches = 0
        for retained_index in range(len(retained)):
            ref row = retained[retained_index]
            closed(row, ["byte_count", "objdump_output", "object_sha256"])
            if digest(field(row, "object_sha256")) == sha:
                matches += 1
                if text(field(row, "byte_count")) != text(
                    field(observed[index], "byte_count")
                ):
                    raise _io("max_compiled_gpu_object_extent_mismatch")
                _require_non_matrix_decode(text(field(row, "objdump_output")))
        if matches != 1:
            raise _io("max_compiled_gpu_object_identity_ambiguous")


def _qualify_current_receipt(
    receipt_bytes: List[UInt8], current_bytes: List[UInt8]
) raises OperationFailure:
    _require_build_owned_candidate_receipt(receipt_bytes)
    _qualify_receipt_columns(receipt_bytes, current_bytes)


def _qualify_receipt_columns(
    receipt_bytes: List[UInt8], current_bytes: List[UInt8]
) raises OperationFailure:
    # Pure private join owner. Production always calls the immutable-build
    # authority check above first. Synthetic unit inputs exercise joins only;
    # this helper grants neither build ownership nor capability admission.
    var receipt = _json_value(receipt_bytes)
    var current = _json_value(current_bytes)
    require_mapped_file_authentication(current)
    if canonical(receipt) != receipt_bytes:
        raise _io("max_compiled_evidence_not_canonical")
    closed(
        receipt,
        [
            "code_objects",
            "host_link",
            "loaded_files",
            "scope",
            "virtual_system_images",
        ],
    )
    if (
        text(field(receipt, "scope"))
        != "max_owned_routes_emitted_and_closed_link_non_use_v1"
    ):
        raise _io("max_compiled_evidence_scope_mismatch")
    var image = field(current, "consumed_image")
    var retained_link = field(receipt, "host_link")
    closed(retained_link, ["needed_libraries", "undefined_symbols"])
    _require_consumed_objects(
        field(image, "consumed_gpu_objects"), field(receipt, "code_objects")
    )
    _require_equal_list(
        field(image, "needed_libraries"),
        field(retained_link, "needed_libraries"),
        "needed_libraries",
    )
    _require_equal_list(
        field(image, "undefined_symbols"),
        field(retained_link, "undefined_symbols"),
        "undefined_symbols",
    )
    _require_non_matrix_host_imports(
        field(image, "undefined_symbols"), field(image, "needed_libraries")
    )
    _require_file_catalog(
        field(current, "loaded_files"), field(receipt, "loaded_files"), False
    )
    _require_file_catalog(
        field(current, "virtual_system_images"),
        field(receipt, "virtual_system_images"),
        True,
    )


def capture_max_gpu_compiled_non_use(
    closure: MaxGpuActualLinkClosure,
) -> MaxGpuCompiledNonUseEvidence:
    var result = MaxGpuCompiledNonUseEvidence(
        List[UInt8](), List[UInt8](), Optional[String]()
    )
    try:
        result.current_link_bytes = canonical(
            encode_max_gpu_link_closure(closure)
        )
        if closure.failure_stage:
            raise _io(
                "max_compiled_current_link_capture_incomplete:"
                + closure.failure_stage.value()
            )
        # Index3 is the optional immutable compiler artifact, not a CWD file
        # or a caller-requested path. No implicit ABI or default proof is invented.
        var count = external_call["kamerton_mojo_build_input_size", Int64](
            UInt32(3)
        )
        if count == 0:
            raise _io(
                "max_compiled_build_owned_evidence_not_installed: this build contains no compiled-route evidence. "
                + "Keep capability observations unresolved until a current candidate is qualified and included by the controlled build; an arbitrary receipt is not a repair."
            )
        result.receipt_bytes = _embedded(UInt32(3))
        _qualify_current_receipt(
            result.receipt_bytes, result.current_link_bytes
        )
    except error:
        result.failure_stage = Optional(error.message())
    return result^


def _require_recaptured_link_closure(
    actual: MaxGpuActualLinkClosure, expected_bytes: List[UInt8]
) raises OperationFailure:
    # Same recapture boundary in production and focused column-only controls;
    # this proves neither the original capture nor immutable receipt authority.
    if actual.failure_stage:
        raise _io(
            "max_compiled_current_link_capture_incomplete:"
            + actual.failure_stage.value()
        )
    if canonical(encode_max_gpu_link_closure(actual)) != expected_bytes:
        raise _io("max_compiled_current_image_evidence_mismatch")


def _record_missing_compiled_proof(
    mut facts: MaxGpuCapabilityAssessment, stage: String
):
    # Only unresolved questions lack proof; independent true/false details and
    # the excluded private FP16 slots do not acquire a missing-proof suffix.
    for index in range(len(facts.predicates)):
        ref observation = facts.predicates[index]
        if (
            observation.dtype != "fp16"
            and observation.predicate_kind != "type_present"
            and observation.disposition == MaxGpuCapabilityDisposition.unknown
        ):
            observation.detail_identifier += ":" + stage


def bind_max_gpu_compiled_non_use(
    mut facts: MaxGpuCapabilityAssessment,
    evidence: MaxGpuCompiledNonUseEvidence,
) raises OperationFailure:
    # Requalify bytes here; a caller-crafted success/error label is no authority.
    if evidence.failure_stage:
        _record_missing_compiled_proof(facts, evidence.failure_stage.value())
        return
    if len(evidence.receipt_bytes) == 0:
        return
    var actual = capture_max_gpu_link_closure()
    _require_recaptured_link_closure(actual, evidence.current_link_bytes)
    _qualify_current_receipt(
        evidence.receipt_bytes, evidence.current_link_bytes
    )
    try:
        facts.validate()
    except _:
        raise _io("max_compiled_route_observation_denominator_invalid")
    if facts.api != "hip" or facts.ordinal != 0:
        raise _io("max_compiled_route_observation_owner_invalid")
    var detail = "max_owned_compiled_route_non_use:" + _digest(
        evidence.receipt_bytes
    )
    var expected: List[String] = [
        "max_owned_bf16_projection_kat_raw_words:0:16256",
        "max_owned_fp16_compute_dispatch_refused",
        "max_owned_fp32_projection_kat_raw_words:0:1065353216",
    ]
    var dtypes: List[String] = ["bf16", "fp16", "fp32"]
    # Public successor answers exclude FP16; retained private diagnostic slots
    # do not acquire a negative from an operation that was not executed.
    var positions: List[Int] = [0, 2]
    for index in positions:
        ref library = facts.predicates[index * 3 + 1]
        ref native = facts.predicates[index * 3 + 2]
        if (
            library.dtype != dtypes[index]
            or native.dtype != dtypes[index]
            or library.predicate_kind != "library_accelerated"
            or native.predicate_kind != "native_matrix_core_on_this_device"
        ):
            raise _io("max_compiled_route_observation_denominator_invalid")
        # Native non-use is compile-target relative. Library non-use additionally
        # requires the actual owned BF16/FP32 runtime KAT.
        if native.disposition == MaxGpuCapabilityDisposition.unknown:
            native.disposition = MaxGpuCapabilityDisposition.unsupported
            native.query_identifier = (
                "max_owned_emitted_and_linked_matrix_non_use_v1"
            )
            native.detail_identifier = detail
        if (
            library.disposition == MaxGpuCapabilityDisposition.unknown
            and library.detail_identifier == expected[index]
        ):
            library.disposition = MaxGpuCapabilityDisposition.unsupported
            library.detail_identifier += ":" + detail
