"""Selected backend-free common KATs executed by existing product owners.

Four common successes are deliberately not a completed public selftest: the
admitted route still owes its graph and optimizer rows and roster admission.
Expected bytes are always independently captured retained CAS assets.
"""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration.admission import (
    parse_configuration,
    validate_configuration,
)
from kamerton_mojo.configuration.initialization_input import (
    _parse_lowercase_hex_word,
    decode_initialization_input,
)
from kamerton_mojo.configuration.records import (
    AuthenticatedInitializationInput,
)
from kamerton_mojo.configuration.aggregate_records import (
    ConfigurationRecord,
)
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.data_type.errors import DataTypeError
from kamerton_mojo.data_type.scalar_conversion import convert_scalar
from kamerton_mojo.engine.errors import ParameterInitializationError
from kamerton_mojo.engine.initialization import InitializedEngine, initialize
from kamerton_mojo.engine.state import dump_state
from kamerton_mojo.random_number_generation.errors import RandomInputError
from kamerton_mojo.random_number_generation.normal_conversion import (
    _convert_word_pair,
)
from kamerton_mojo.random_number_generation.permutation import (
    _PhiloxBlock,
    _philox4x32_10,
)
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_scalar_selftest_generation,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _SELFTEST_COMMON_COUNT,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.types import RunnerJsonValue


def _hex_word(value: String, digits: Int) raises OperationFailure -> UInt64:
    try:
        return _parse_lowercase_hex_word(value, 0, digits)
    except _:
        raise _io("selftest_word_encoding_invalid")


def _append_word(mut bytes: List[UInt8], word: UInt64, count: Int):
    for index in range(count):
        bytes.append(UInt8((word >> UInt64(8 * index)) & UInt64(255)))


def _scalar_conversion_bytes(
    input: RunnerJsonValue,
) raises OperationFailure -> List[UInt8]:
    closed(
        input,
        [
            "asset_id",
            "contract_id",
            "generation_identity",
            "golden_status",
            "negative_witnesses",
            "routes",
            "schema",
        ],
    )
    var routes = field(input, "routes")
    # UTF-8 route order is selected by PROTOCOL-001, not JSON object iteration.
    var names: List[String] = [
        "fp64_to_bf16_direct_rne_v1",
        "fp64_to_fp32_direct_rne_v1",
    ]
    closed(routes, names)
    var output = List[UInt8]()
    for name in names:
        var route = field(routes, name)
        closed(
            route,
            [
                "destination_dtype",
                "intermediate_dtypes",
                "rounding",
                "route_id",
                "source_dtype",
                "vectors",
            ],
        )
        var destination = text(field(route, "destination_dtype"))
        if (
            text(field(route, "route_id")) != name
            or text(field(route, "source_dtype")) != "fp64"
            or text(field(route, "rounding")) != "round_to_nearest_ties_to_even"
            or len(array(field(route, "intermediate_dtypes"))) != 0
            or destination != "bf16"
            and destination != "fp32"
        ):
            raise _io("selftest_scalar_conversion_route_mismatch")
        var vectors = array(field(route, "vectors"))
        for vector_index in range(len(vectors)):
            var vector = vectors[vector_index].copy()
            closed(
                vector, ["case_id", "expected_destination_bits", "source_bits"]
            )
            var source = _hex_word(text(field(vector, "source_bits")), 16)
            var observed: UInt64
            try:
                observed = convert_scalar(
                    source,
                    ElementDataType.from_identifier("fp64"),
                    ElementDataType.from_identifier(destination),
                )
            except error:
                if error == DataTypeError.non_finite_value:
                    raise OperationFailure(
                        3, False, "selftest_scalar_conversion_non_finite"
                    )
                raise _io(
                    "selftest_scalar_conversion_product_refusal:"
                    + error.identifier()
                )
            _append_word(output, observed, 2 if destination == "bf16" else 4)
    return output^


def _initialization_bytes(
    input: RunnerJsonValue, fixtures: _AuthenticatedSelftestFixtures
) raises OperationFailure -> List[UInt8]:
    closed(
        input,
        [
            "configuration",
            "contract_id",
            "fixture_id",
            "initialization_input",
            "source_case_manifests",
            "source_initialization_record",
        ],
    )
    var configuration_reference = field(input, "configuration")
    var initialization_reference = field(input, "initialization_input")
    var configuration_bytes = fixtures.referenced_content(
        configuration_reference
    )
    var initialization_bytes = fixtures.referenced_content(
        initialization_reference
    )
    _ = fixtures.referenced_content(
        field(input, "source_initialization_record")
    )
    var sources = array(field(input, "source_case_manifests"))
    for index in range(len(sources)):
        _ = fixtures.referenced_content(sources[index])
    var configuration: ConfigurationRecord
    var initialization: AuthenticatedInitializationInput
    var configuration_sha256 = digest(field(configuration_reference, "sha256"))
    var initialization_sha256 = digest(
        field(initialization_reference, "sha256")
    )
    try:
        configuration = validate_configuration(
            parse_configuration(
                configuration_bytes,
                UInt64(len(configuration_bytes)),
                configuration_sha256,
            )
        )
        initialization = decode_initialization_input(
            initialization_bytes,
            UInt64(len(initialization_bytes)),
            initialization_sha256,
        )
    except _:
        raise _io("selftest_initialization_input_refused")
    # The backend-free KAT uses only the model/seed. The retained canonical
    # execution identity is not relabeled or admitted as a Mojo route.
    var engine: InitializedEngine
    try:
        engine = initialize(configuration.model_configuration(), initialization)
    except error:
        if (
            error
            == ParameterInitializationError.strict_scalar_semantics_unsupported
        ):
            raise OperationFailure(
                5, False, "selftest_strict_normal_provider_unavailable"
            )
        if error == ParameterInitializationError.non_finite_value:
            raise OperationFailure(
                3, False, "selftest_initialization_non_finite"
            )
        raise _io(
            "selftest_initialization_product_refusal:" + error.identifier()
        )
    try:
        return dump_state(engine).bytes()
    except _:
        raise _io("selftest_initialization_dump_refused")


def _normal_bytes(
    input: RunnerJsonValue, fixtures: _AuthenticatedSelftestFixtures
) raises OperationFailure -> List[UInt8]:
    closed(
        input,
        [
            "contract_id",
            "fixture_id",
            "operation_order",
            "output_encoding",
            "strict_math_sha256",
            "vectors",
        ],
    )
    if (
        text(field(input, "output_encoding"))
        != "binary32_little_endian_vector_order"
    ):
        raise _io("selftest_normal_output_encoding_mismatch")
    _ = fixtures.content(digest(field(input, "strict_math_sha256")))
    var provider: _StrictNormalMath
    try:
        provider = _StrictNormalMath()
    except _:
        raise OperationFailure(
            5, False, "selftest_strict_normal_provider_unavailable"
        )
    var output = List[UInt8]()
    var vectors = array(field(input, "vectors"))
    for index in range(len(vectors)):
        var vector = vectors[index].copy()
        closed(vector, ["case_id", "first_word_bits", "second_word_bits"])
        var first = UInt32(_hex_word(text(field(vector, "first_word_bits")), 8))
        var second = UInt32(
            _hex_word(text(field(vector, "second_word_bits")), 8)
        )
        var observed: Optional[Float32]
        try:
            observed = _convert_word_pair(first, second, provider)
        except error:
            if error == RandomInputError.strict_scalar_semantics_unsupported:
                raise OperationFailure(
                    5, False, "selftest_strict_normal_provider_unavailable"
                )
            raise OperationFailure(
                3,
                False,
                "selftest_normal_product_refusal:" + error.identifier(),
            )
        if not observed:
            raise _io("selftest_normal_retained_accepted_pair_refused")
        _append_word(output, UInt64(bitcast[DType.uint32](observed.value())), 4)
    return output^


def _permutation_bytes(
    input: RunnerJsonValue,
) raises OperationFailure -> List[UInt8]:
    closed(input, ["contract_id", "fixture_id", "output_encoding", "vectors"])
    if (
        text(field(input, "output_encoding"))
        != "uint32_little_endian_vector_order"
    ):
        raise _io("selftest_permutation_output_encoding_mismatch")
    var output = List[UInt8]()
    var vectors = array(field(input, "vectors"))
    for index in range(len(vectors)):
        var vector = vectors[index].copy()
        closed(vector, ["counter_words", "key_words"])
        var counter = array(field(vector, "counter_words"))
        var key = array(field(vector, "key_words"))
        if len(counter) != 4 or len(key) != 2:
            raise _io("selftest_permutation_word_count_mismatch")
        var observed = _philox4x32_10(
            _PhiloxBlock(
                UInt32(_hex_word(text(counter[0]), 8)),
                UInt32(_hex_word(text(counter[1]), 8)),
                UInt32(_hex_word(text(counter[2]), 8)),
                UInt32(_hex_word(text(counter[3]), 8)),
            ),
            UInt32(_hex_word(text(key[0]), 8)),
            UInt32(_hex_word(text(key[1]), 8)),
        )
        for lane in range(4):
            _append_word(output, UInt64(observed._word(UInt8(lane))), 4)
    return output^


@fieldwise_init
struct _CommonSelftestResult(Movable):
    """Private exact-byte evidence, not a public complete-roster verdict."""

    var fixture_id: String
    var expected_sha256: String
    var observed_sha256: String
    var byte_count: UInt64
    var observed_bytes: List[UInt8]


def _execute_common_selftests(
    fixtures: _AuthenticatedSelftestFixtures,
    names: List[String],
) raises OperationFailure -> List[_CommonSelftestResult]:
    var contracts: List[String] = [
        "kamerton:scalar_conversion_kat:1.0",
        "kamerton:initialization:1.0",
        "kamerton:engine_protocol:1.0",
        "kamerton:engine_protocol:1.0",
    ]
    var rows = fixtures.common_rows()
    if len(rows) != _SELFTEST_COMMON_COUNT:
        raise _io("selftest_common_inventory_incomplete")
    var results = List[_CommonSelftestResult]()
    for index in range(len(names)):
        var row = rows[index].copy()
        closed(
            row,
            [
                "fixture_id",
                "purpose",
                "contract_id",
                "input_sha256",
                "comparison",
            ],
        )
        if (
            text(field(row, "fixture_id")) != names[index]
            or text(field(row, "purpose")) != names[index]
            or text(field(row, "contract_id")) != contracts[index]
        ):
            raise _io("selftest_common_row_identity_mismatch")
        var comparison = field(row, "comparison")
        closed(comparison, ["kind", "expected_sha256"])
        if text(field(comparison, "kind")) != "exact_bytes":
            raise _io("selftest_common_comparison_kind_mismatch")
        var expected_sha256 = digest(field(comparison, "expected_sha256"))
        var expected = fixtures.content(expected_sha256)
        var input_sha256 = digest(field(row, "input_sha256"))
        var input = _json_value(fixtures.content(input_sha256))
        var observed: List[UInt8]
        if index == 0:
            authenticate_scalar_selftest_generation(
                fixtures, input, input_sha256
            )
            observed = _scalar_conversion_bytes(input)
        elif index == 1:
            observed = _initialization_bytes(input, fixtures)
        elif index == 2:
            observed = _normal_bytes(input, fixtures)
        else:
            observed = _permutation_bytes(input)
        var observed_sha256 = _digest(observed)
        if observed != expected or observed_sha256 != expected_sha256:
            raise _io("selftest_common_exact_bytes_failed:" + names[index])
        results.append(
            _CommonSelftestResult(
                names[index],
                expected_sha256,
                observed_sha256,
                UInt64(len(observed)),
                observed^,
            )
        )
    return results^


def execute_common_selftests(
    fixtures: _AuthenticatedSelftestFixtures,
) raises OperationFailure -> List[_CommonSelftestResult]:
    """Use the same current generated common rows for both build-owned selectors."""
    return execute_build_owned_common_selftests(fixtures)


def execute_build_owned_common_selftests(
    fixtures: _AuthenticatedSelftestFixtures,
) raises OperationFailure -> List[_CommonSelftestResult]:
    """Execute only IDs that exactly match the selection."""
    return _execute_common_selftests(
        fixtures,
        [
            "dtype_scalar_conversion_kat",
            "initialization_kat",
            "normal_random_numbers_kat",
            "random_permutation_kat",
        ],
    )
