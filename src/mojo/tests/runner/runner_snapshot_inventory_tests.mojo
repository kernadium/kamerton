"""Independent current projection KATs and authenticated complete-file inventory refusals."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    SnapshotInventoryProjection,
    _append_content_identity,
    parameter_inventory,
    payload_inventory,
)
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.runner.train.training_phase_identity import (
    derive_update_generation,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    write_tensor_pack,
)
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.tensor_view_support import _data_type


def _mixed_pack() raises -> List[UInt8]:
    # Deliberately reverse source order: the codec must establish physical UTF-8 order.
    var records = List[TensorRecord]()
    var bf16 = _data_type("bf16")
    var fp32 = _data_type("fp32")
    try:
        records.append(
            TensorRecord("b", bf16, [UInt64(2)], [UInt8(128), 63, 0, 192])
        )
        records.append(
            TensorRecord("a", fp32, [UInt64(1)], [UInt8(0), 0, 128, 63])
        )
        return write_tensor_pack(records, ResourceBudget(196, 2, 8))
    except _:
        raise Error("unexpected_snapshot_fixture_encoding_refusal")


def _reference(bytes: List[UInt8]) raises -> ArtifactReference:
    return ArtifactReference(
        "activation_cache",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "not-part-of-content-identity.stpk",
        String(len(bytes)),
        _hash(bytes),
    )


def _payload(
    bytes: List[UInt8], reference: ArtifactReference
) raises -> SnapshotInventoryProjection:
    try:
        return payload_inventory(bytes, reference, ResourceBudget(256, 2, 8))
    except error:
        raise Error("unexpected_payload_projection_refusal:" + error.message())


def test_should_match_independent_five_field_inventory_sha_when_graph_order_is_projected() raises:
    # Given: The scalar biased GRAPH model with eight known five-field descriptors.
    var model = _model(
        input_width=1, model_width=1, intermediate_width=1, output_width=1
    )
    var actual: SnapshotInventoryProjection
    # When: The projection traverses GRAPH generation order, not TensorPack name order.
    try:
        actual = parameter_inventory(model)
    except error:
        raise Error(
            "unexpected_parameter_projection_refusal:" + error.message()
        )
    # Then: SHA equals independently assembled canonical rows hashed with Node crypto/OpenSSL.
    assert_equal(
        actual.sha256(),
        "30abd277400ed09c3f94beec1256e6f760582539eaa9ae6590a15f925aff237b",
    )


def test_should_preserve_exact_phase_generation_when_optimizer_owner_is_shared() raises:
    # Given: Independently framed role-normalized five-field content identities.
    var input = ArtifactReference(
        "train_input_009",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "input/changed-path.stpk",
        "128",
        String("4") * 64,
    )
    var target = ArtifactReference(
        "train_target_009",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "target/changed-path.stpk",
        "128",
        String("5") * 64,
    )
    var freeze = ArtifactReference(
        "freeze_selection",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "changed-freeze-path.json",
        "128",
        String("6") * 64,
    )
    var actual: String
    # When: The existing optimizer owner derives the exact role-normalized phase generation.
    try:
        actual = derive_update_generation(
            String("0") * 64,
            String("1") * 64,
            UInt64(7),
            input,
            target,
            freeze,
            String("2") * 64,
        )
    except error:
        raise Error("unexpected_phase_kat_refusal:" + error.message())
    # Then: Independent SHA-256 of the eight UInt64BE-length-framed current values.
    assert_equal(
        actual,
        "ec12e41d37bdead4637a2cc3ddfc445b94b059cd47a2f3c043068b9789f88e1a",
    )


def test_should_match_inventory_kat_when_mixed_dtype_absolute_offsets_are_projected() raises:
    # Given: A complete physical a:FP32[1], b:BF16[2] TensorPack with known alignment.
    var bytes = _mixed_pack()
    var reference = _reference(bytes)
    # When: The full file is authenticated and strictly decoded before projecting its rows.
    var actual = _payload(bytes, reference)
    # Then: Every field and the independently computed canonical-array SHA are exact.
    assert_equal(
        String(from_utf8=actual.bytes()),
        '[{"dtype_code":1,"name":"a","payload_byte_count":"4","payload_offset_bytes":"128","shape_dimensions":["1"]},{"dtype_code":4,"name":"b","payload_byte_count":"4","payload_offset_bytes":"192","shape_dimensions":["2"]}]',
    )
    assert_equal(
        actual.sha256(),
        "89073ad3572e2375c07e19a80677a3f76b43f42444b84220b4d602cc2053327b",
    )


def _refusal(bytes: List[UInt8], reference: ArtifactReference) -> Int32:
    try:
        _ = payload_inventory(bytes, reference, ResourceBudget(256, 2, 8))
    except error:
        return error.exit_code()
    return -1


def test_should_require_complete_authentication_when_padding_crc_or_eof_is_mutated() raises:
    # Given: Wrong SHA plus separately reauthenticated bad padding, CRC and trailing-byte files.
    var original = _mixed_pack()
    var wrong_sha = _reference(original)
    wrong_sha._sha256 = String("0") * 64
    var padding = original.copy()
    padding[73] = 1
    var crc = original.copy()
    crc[128] ^= UInt8(1)
    var trailing = original.copy()
    trailing.append(0)
    # When: No inventory-only digest or recomputed full SHA can waive strict TensorPack structure.
    # Then: Each current complete-file authentication/format failure is IO exit four.
    assert_equal(_refusal(original, wrong_sha), Int32(4))
    assert_equal(_refusal(padding, _reference(padding)), Int32(4))
    assert_equal(_refusal(crc, _reference(crc)), Int32(4))
    assert_equal(_refusal(trailing, _reference(trailing)), Int32(4))


def test_should_remove_only_path_when_projecting_content_identity() raises:
    # Given: One current artifact reference with an intentionally irrelevant filesystem path.
    var bytes = _mixed_pack()
    var reference = _reference(bytes)
    var actual = List[UInt8]()
    # When: The exact five-field content identity is serialized.
    _append_content_identity(actual, reference)
    # Then: All content fields survive and path is excluded, without changing the input reference.
    assert_equal(
        String(from_utf8=actual),
        '{"byte_count":"196","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"activation_cache","sha256":"'
        + reference.sha256()
        + '"}',
    )
    assert_equal(reference.path(), "not-part-of-content-identity.stpk")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
