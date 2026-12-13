"""Authored CPU candidate joins and refusal controls, not device qualification."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.capability.max_gpu_compiled_non_use import (
    _require_build_owned_candidate_receipt,
    _qualify_receipt_columns,
    _require_file_catalog,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from tests.max_gpu.link.max_gpu_link_unit_fixtures import (
    _synthetic_receipt,
    _synthetic_full_current,
    _schema_only_authentication_record,
)
from kamerton_mojo.runner.capability.max_gpu_compiled_image import (
    MaxGpuCompiledImageFacts,
    observe_max_gpu_compiled_image,
)
from tests.max_gpu.compiled.compiled_image_test_support import (
    _synthetic_compiled_image,
)
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    MaxGpuActualLinkClosure,
    MaxGpuLinkedImage,
    encode_max_gpu_link_closure,
)


def _expect_synthetic_join_refusal(
    receipt: String, current: String, reason: String
) raises:
    var refused = False
    try:
        _qualify_receipt_columns(
            List(receipt.as_bytes()), List(current.as_bytes())
        )
    except error:
        refused = True
        if reason == "max_compiled_route_non_matrix_decode_unresolved":
            assert_equal(
                error.message(),
                reason
                + ": matrix instructions or incomplete decoding block a non-use proof. Inspect the complete current-object disassembly and resolve the route or decoder; do not replace it with a source label or infer execution.",
            )
        elif reason == "max_compiled_vendor_matrix_reference_unresolved":
            assert_equal(
                error.message(),
                reason
                + ": a vendor matrix symbol or needed library remains in the current link closure. Resolve that dependency and recheck all current object/import/library columns before claiming non-use; a reference alone does not prove execution. Non-use evidence integrity is non-waivable: do not delete observed columns or supply a caller receipt; retain NoEvidence until the dependency is resolved and qualification is reviewed.",
            )
        else:
            assert_equal(error.message(), reason)
        assert_equal(error.is_unimplemented(), False)
    assert_equal(refused, True)


def _canonical_unit_receipt(source: String) raises -> String:
    var bytes: List[UInt8]
    try:
        bytes = canonical(_json_value(List(source.as_bytes())))
    except error:
        raise Error("synthetic_receipt_parse_failed:" + error.message())
    return String(from_utf8=bytes)


def test_should_join_all_columns_when_synthetic_unit_receipt_is_complete() raises:
    # Given: explicitly synthetic independent columns, no retained physical data.
    var receipt = _synthetic_receipt()
    var current = _synthetic_full_current()
    # When: the exact production join helper reaches its last virtual-file join.
    try:
        _qualify_receipt_columns(
            List(receipt.as_bytes()), List(current.as_bytes())
        )
    except error:
        raise Error("synthetic_unit_full_join_refused:" + error.message())
    # Then: parser/join coverage passes but immutable-build authority still fails.
    var refused = False
    try:
        _require_build_owned_candidate_receipt(List(receipt.as_bytes()))
    except error:
        refused = True
        assert_equal(
            error.message(),
            "max_compiled_route_artifact_not_admitted_candidate: no current compiled-route candidate is qualified. Complete current-image object/decode and closed-link qualification before adding build-owned evidence; caller receipts cannot supply it.",
        )
    assert_equal(refused, True)


def test_should_refuse_join_when_each_synthetic_later_column_is_damaged() raises:
    # Given: a complete synthetic join, never shipping qualification evidence.
    var receipt = _synthetic_receipt()
    var current = _synthetic_full_current()
    var damaged: List[String] = [
        receipt + " ",
        receipt.replace('"scope":', '"extra":0,"scope":'),
        receipt.replace(
            "max_owned_routes_emitted_and_closed_link_non_use_v1",
            "unit-wrong-scope",
        ),
        receipt.replace('"byte_count":"4"', '"byte_count":"5"'),
        receipt.replace("s_endpgm", "v_wmma"),
        receipt.replace("unit-lib", "wrong-lib"),
        receipt.replace("unit-symbol", "wrong-symbol"),
        receipt.replace('"needed_libraries":', '"extra":0,"needed_libraries":'),
        receipt.replace('"byte_count":"16"', '"byte_count":"17"'),
        receipt.replace('"byte_count":"8"', '"byte_count":"9"'),
    ]
    var reasons: List[String] = [
        "max_compiled_evidence_not_canonical",
        "incomplete_or_unknown_snapshot_json_object",
        "max_compiled_evidence_scope_mismatch",
        "max_compiled_gpu_object_extent_mismatch",
        "max_compiled_route_non_matrix_decode_unresolved",
        "max_compiled_link_columns_mismatch:needed_libraries",
        "max_compiled_link_columns_mismatch:undefined_symbols",
        "incomplete_or_unknown_snapshot_json_object",
        "max_compiled_loaded_image_identity_mismatch",
        "max_compiled_loaded_image_identity_mismatch",
    ]
    # When: one named later join at a time changes after schema admission.
    for index in range(len(damaged)):
        var selected = damaged[
            index
        ] if index == 0 else _canonical_unit_receipt(damaged[index])
        # Then: its exact typed refusal must be reached, not an earlier schema error.
        _expect_synthetic_join_refusal(selected, current, reasons[index])


def test_should_refuse_full_join_when_synthetic_wrapper_has_no_consumed_objects() raises:
    # Given: a synthetic full candidate versus a partial wrapper current image.
    var current = _synthetic_full_current()
    var objects = (
        '[{"byte_count":"4","offset":"0","sha256":"' + String("2") * 64 + '"}]'
    )
    # When: the same production column join reaches the object denominator.
    # Then: even otherwise-valid synthetic wrapper columns cannot qualify full.
    _expect_synthetic_join_refusal(
        _synthetic_receipt(),
        current.replace(objects, "[]"),
        "max_compiled_gpu_object_denominator_mismatch",
    )


def _encoded_vendor_columns(
    symbol: String, library: String
) raises -> Tuple[String, String]:
    var bytes = _synthetic_compiled_image(symbol, library)
    var image: MaxGpuCompiledImageFacts
    try:
        image = observe_max_gpu_compiled_image(bytes)
    except error:
        raise Error("synthetic_vendor_image_refused:" + error.message())
    assert_equal(image.undefined_symbols, [symbol])
    assert_equal(image.needed_libraries, [library])
    # Explicit schema-only backing/authentication, not a current-PID capture.
    # The production encoder, however, must derive the real ELF import columns.
    var closure = MaxGpuActualLinkClosure(
        bytes^,
        [MaxGpuLinkedImage("/fixture/backing", 16, String("0") * 64)],
        [MaxGpuLinkedImage("unit-vdso", 8, String("3") * 64)],
        List(("[" + _schema_only_authentication_record() + "]").as_bytes()),
        Optional[String](),
    )
    var current_bytes: List[UInt8]
    try:
        current_bytes = canonical(encode_max_gpu_link_closure(closure))
    except error:
        raise Error("synthetic_vendor_columns_refused:" + error.message())
    var current = String(from_utf8=current_bytes)
    var receipt = (
        _synthetic_receipt()
        .replace("unit-symbol", symbol)
        .replace("unit-lib", library)
    )
    receipt = receipt.replace('"byte_count":"4"', '"byte_count":"128"').replace(
        String("2") * 64, image.code_objects[0].sha256
    )
    return (receipt, current)


def test_should_refuse_non_use_when_production_encoder_exposes_vendor_matrix_symbols() raises:
    # Given: Each authored ELF contains an actual vendor ABI spelling, including
    # another Lt routine, classic BLAS, and a versioned symbol. Not execution.
    for symbol in [
        String("hipblasLtMatmul"),
        String("hipblasLtMatmulAlgoGetHeuristic"),
        String("hipblasSgemmStridedBatched"),
        String("rocblas_gemm_ex"),
        String("rocblas_sgemm@ROCBLAS_4"),
        String("cublasGemmEx"),
    ]:
        var columns = _encoded_vendor_columns(symbol, "libunit.so")
        # When: Production ELF observation/encoding supplies matching columns.
        # Then: The semantic vendor guard, not a list mismatch, refuses non-use.
        _expect_synthetic_join_refusal(
            columns[0],
            columns[1],
            "max_compiled_vendor_matrix_reference_unresolved",
        )


def test_should_refuse_non_use_when_needed_vendor_library_has_no_selected_symbol() raises:
    # Given: Vendor DT_NEEDED alone blocks non-use even with a benign symbol.
    for library in [
        String("libhipblaslt.so.1"),
        String("libhipblas.so.2"),
        String("librocblas.so.4"),
    ]:
        var columns = _encoded_vendor_columns("unit-symbol", library)
        # When: The same production encoder exposes those dependency columns.
        # Then: Matching library columns cannot certify a non-use negative.
        _expect_synthetic_join_refusal(
            columns[0],
            columns[1],
            "max_compiled_vendor_matrix_reference_unresolved",
        )


def test_should_join_encoded_columns_when_imports_are_benign_synthetic_controls() raises:
    # Given: Identical authored format/encoder path without a vendor dependency.
    var columns = _encoded_vendor_columns("unit-symbol", "libunit.so")
    # When: The full column join consumes production-encoded benign imports.
    try:
        _qualify_receipt_columns(
            List(columns[0].as_bytes()), List(columns[1].as_bytes())
        )
    except error:
        raise Error("synthetic_benign_join_refused:" + error.message())
    # Then: The join reaches its end, but grants no build or capability admission.


def test_should_refuse_catalog_when_duplicate_names_hide_retained_extra_row() raises:
    # Given: duplicate observed A/A and retained A/X synthetic rows in both catalogs.
    var variants: List[Bool] = [False, True]
    # When: the exact regular and virtual catalog owner joins each namespace.
    for virtual in variants:
        var key = String("loader_name") if virtual else String("path")
        var hash_key = String(
            "readable_load_segment_sha256"
        ) if virtual else String("sha256")
        var row = (
            '{"byte_count":"8","'
            + key
            + '":"unit-A","'
            + hash_key
            + '":"'
            + String("0") * 64
            + '"}'
        )
        var observed = "[" + row + "," + row + "]"
        var retained = "[" + row + "," + row.replace("unit-A", "unit-X") + "]"
        var refused = False
        try:
            _require_file_catalog(
                _json_value(List(observed.as_bytes())),
                _json_value(List(retained.as_bytes())),
                virtual,
            )
        except error:
            refused = True
            assert_equal(
                error.message(), "max_compiled_loaded_image_identity_ambiguous"
            )
        # Then: duplicate observed names cannot leave the retained X unjoined.
        assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
