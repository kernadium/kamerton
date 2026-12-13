"""BDD tests for Mojo data-type identity and direct scalar conversion."""

from std.pathlib import Path
from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type import (
    convert_scalar,
    DataTypeError,
    ElementDataType,
)


def _read_scalar_kat() raises -> String:
    var asset_bytes: List[UInt8]
    with open(
        Path("spec/assets/conversion-kat/scalar-conversion-kat.v1.json"), "r"
    ) as handle:
        asset_bytes = handle.read_bytes()
    var asset = String(from_utf8=asset_bytes)
    if (
        len(asset.split('"contract_id":"kamerton:scalar_conversion_kat:1.0"'))
        != 2
    ):
        raise Error("scalar KAT contract identity mismatch")
    return asset^


def _parse_lower_hex(value: String) raises -> UInt64:
    if value.byte_length() == 0 or value.byte_length() > 16:
        raise Error("scalar KAT hexadecimal width is invalid")
    var result = UInt64(0)
    for character in value.as_bytes():
        var decimal = character >= 48 and character <= 57
        var lowercase_hex = character >= 97 and character <= 102
        if not decimal and not lowercase_hex:
            raise Error("scalar KAT hexadecimal digit is invalid")
        var digit = character - (UInt8(48) if decimal else UInt8(87))
        result = (result << UInt64(4)) | UInt64(digit)
    return result


def _field(row: String, marker: String) raises -> String:
    var parts = row.split(marker)
    if len(parts) != 2:
        raise Error("scalar KAT row is missing a required field")
    var tail = String(parts[1])
    var value = tail.split('"')
    if len(value) < 2:
        raise Error("scalar KAT string field is not closed")
    return String(value[0])


def _convert_admitted(
    source_bits: UInt64,
    source_data_type: ElementDataType,
    destination_data_type: ElementDataType,
) raises -> UInt64:
    try:
        return convert_scalar(
            source_bits, source_data_type, destination_data_type
        )
    except error:
        raise Error("unexpected_conversion_refusal:" + error.identifier())


def _data_type_admitted(identifier: String) raises -> ElementDataType:
    try:
        return ElementDataType.from_identifier(identifier)
    except error:
        raise Error("unexpected_data_type_refusal:" + error.identifier())


def _exercise_route(
    asset: String,
    route_marker: String,
    destination: ElementDataType,
    expected_count: Int,
) raises -> Int:
    var route_parts = asset.split(route_marker)
    if len(route_parts) != 2:
        raise Error("scalar KAT route marker is not unique")
    var route_body = String(route_parts[1])
    var vector_parts = route_body.split('"vectors":[')
    if len(vector_parts) < 2:
        raise Error("scalar KAT route has no vector array")
    var vector_tail = String(vector_parts[1])
    var vector_end = vector_tail.split("]}")
    var rows = String(vector_end[0]).split("},{")
    if len(rows) != expected_count:
        raise Error("scalar KAT route vector count mismatch")
    var fp64 = _data_type_admitted("fp64")
    for row_slice in rows:
        var row = String(row_slice)
        var case_id = _field(row, '"case_id":"')
        var source = _parse_lower_hex(_field(row, '"source_bits":"'))
        var expected = _parse_lower_hex(
            _field(row, '"expected_destination_bits":"')
        )
        if _convert_admitted(source, fp64, destination) != expected:
            raise Error(
                "scalar KAT mismatch: "
                + destination.identifier()
                + "_"
                + case_id
            )
    return len(rows)


def _exercise_negative_witnesses(asset: String) raises -> Int:
    var marker = '"negative_witnesses":{"fp64_to_bf16_direct_rne_v1":['
    var sections = asset.split(marker)
    if len(sections) != 2:
        raise Error("scalar KAT negative-witness marker is not unique")
    var tail = String(sections[1])
    var end = tail.split("]}")
    var rows = String(end[0]).split("},{")
    var fp64 = _data_type_admitted("fp64")
    var bf16 = _data_type_admitted("bf16")
    for row_slice in rows:
        var row = String(row_slice)
        var case_id = _field(row, '"case_id":"')
        var source = _parse_lower_hex(_field(row, '"source_bits":"'))
        var direct = _parse_lower_hex(
            _field(row, '"direct_destination_bits":"')
        )
        var via_fp32 = _parse_lower_hex(
            _field(row, '"via_fp32_destination_bits":"')
        )
        var observed = _convert_admitted(source, fp64, bf16)
        if observed != direct or observed == via_fp32:
            raise Error("scalar KAT witness mismatch: " + case_id)
    return len(rows)


def test_should_preserve_identity_and_width_when_data_type_is_admitted() raises:
    # Given: Every closed numerical data-type identifier and byte width.
    var identifiers = [
        "fp32",
        "fp64",
        "fp16",
        "bf16",
        "uint8",
        "int8",
        "uint32",
        "uint64",
    ]
    var byte_counts = [4, 8, 2, 2, 1, 1, 4, 8]
    var observed_identifiers = List[String]()
    var observed_byte_counts = List[Int]()
    # When: Each identifier constructs the semantic value without a wire format.
    for index in range(len(identifiers)):
        var data_type = _data_type_admitted(identifiers[index])
        observed_identifiers.append(data_type.identifier())
        observed_byte_counts.append(data_type.byte_count())
    # Then: The semantic identifiers and numerical storage widths are preserved.
    for index in range(len(identifiers)):
        assert_equal(observed_identifiers[index], identifiers[index])
        assert_equal(observed_byte_counts[index], byte_counts[index])
    var refused = False
    try:
        _ = ElementDataType.from_identifier("float32")
    except error:
        refused = True
        if error != DataTypeError.unknown_element_data_type:
            raise Error("DTYPE_IDENTITY:wrong_error:" + error.identifier())
        assert_equal(error.identifier(), "unknown_element_data_type")
    if not refused:
        raise Error("DTYPE_IDENTITY:unknown_identifier_was_admitted")


def test_should_match_direct_rne_when_conversion_boundaries_are_used() raises:
    # Given: Every direct-conversion vector in the retained shared KAT asset.
    var asset = _read_scalar_kat()
    var fp32 = _data_type_admitted("fp32")
    var bf16 = _data_type_admitted("bf16")

    # When: Each authenticated source row is converted without an intermediate dtype.
    var binary32_count = _exercise_route(
        asset,
        '"fp64_to_fp32_direct_rne_v1":{"destination_dtype":"fp32"',
        fp32,
        15,
    )
    var bfloat16_count = _exercise_route(
        asset,
        '"fp64_to_bf16_direct_rne_v1":{"destination_dtype":"bf16"',
        bf16,
        14,
    )

    # Then: Every stable retained row agrees with its direct-RNE destination.
    assert_equal(binary32_count, 15)
    assert_equal(bfloat16_count, 14)


def test_should_discriminate_direct_route_when_binary32_would_double_round() raises:
    # Given: The three retained binary64-to-bfloat16 double-rounding witnesses.
    var asset = _read_scalar_kat()
    # When: The direct route converts each authenticated exact source payload.
    var witness_count = _exercise_negative_witnesses(asset)
    # Then: Every direct result differs from its via-binary32 neighbour.
    assert_equal(witness_count, 3)


def test_should_refuse_conversion_when_dtype_route_is_not_registered() raises:
    # Given: A scalar route not present in the retained direct-RNE asset.
    var fp32 = _data_type_admitted("fp32")
    var bf16 = _data_type_admitted("bf16")
    # When: The facade is asked to execute that route.
    # Then: It refuses instead of silently widening or substituting a path.
    var refused = False
    try:
        _ = convert_scalar(0, fp32, bf16)
    except error:
        refused = True
        if error != DataTypeError.unsupported_source_dtype:
            raise Error("DTYPE_ROUTE_SOURCE:wrong_error:" + error.identifier())
        assert_equal(error.identifier(), "unsupported_source_dtype")
    if not refused:
        raise Error("DTYPE_ROUTE_SOURCE:route_was_admitted")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
