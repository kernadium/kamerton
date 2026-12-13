"""Mechanical Mojo port of the frozen CORE-MATH binary32 logarithm."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.random_number_generation.errors import RandomInputError


comptime _UPSTREAM_REVISION = "269440ffe229e3f825cb029f1ba89c8cdd7244da"
comptime _UPSTREAM_SOURCE_SHA256 = (
    "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067"
)
comptime _PORT_REVISION = "mojo_core_math_logf_port_v1"


def _reciprocal_table_bits() -> List[UInt64]:
    # contract: exact CORE-MATH `tr` table; changing one bit changes log32.
    return [
        0x3FF0000000000000,
        0x3FEF81F820000000,
        0x3FEF07C1F0000000,
        0x3FEE9131AC000000,
        0x3FEE1E1E1E000000,
        0x3FEDAE6077000000,
        0x3FED41D41D000000,
        0x3FECD85689000000,
        0x3FEC71C71C000000,
        0x3FEC0E0704000000,
        0x3FEBACF915000000,
        0x3FEB4E81B5000000,
        0x3FEAF286BD000000,
        0x3FEA98EF60000000,
        0x3FEA41A41A000000,
        0x3FE9EC8E95000000,
        0x3FE999999A000000,
        0x3FE948B0FD000000,
        0x3FE8F9C190000000,
        0x3FE8ACB90F000000,
        0x3FE8618618000000,
        0x3FE8181818000000,
        0x3FE7D05F41000000,
        0x3FE78A4C81000000,
        0x3FE745D174000000,
        0x3FE702E05C000000,
        0x3FE6C16C17000000,
        0x3FE6816817000000,
        0x3FE642C859000000,
        0x3FE6058160000000,
        0x3FE5C9882C000000,
        0x3FE58ED231000000,
        0x3FE5555555000000,
        0x3FE51D07EB000000,
        0x3FE4E5E0A7000000,
        0x3FE4AFD6A0000000,
        0x3FE47AE148000000,
        0x3FE446F865000000,
        0x3FE4141414000000,
        0x3FE3E22CBD000000,
        0x3FE3B13B14000000,
        0x3FE3813814000000,
        0x3FE3521CFB000000,
        0x3FE323E34A000000,
        0x3FE2F684BE000000,
        0x3FE2C9FB4E000000,
        0x3FE29E412A000000,
        0x3FE27350B9000000,
        0x3FE2492492000000,
        0x3FE21FB781000000,
        0x3FE1F7047E000000,
        0x3FE1CF06AE000000,
        0x3FE1A7B961000000,
        0x3FE1811812000000,
        0x3FE15B1E5F000000,
        0x3FE135C811000000,
        0x3FE1111111000000,
        0x3FE0ECF56C000000,
        0x3FE0C97150000000,
        0x3FE0A6810A000000,
        0x3FE0842108000000,
        0x3FE0624DD3000000,
        0x3FE0410410000000,
        0x3FE0204081000000,
        0x3FE0000000000000,
    ]


def _logarithm_table_bits() -> List[UInt64]:
    # contract: exact CORE-MATH `tl` table; changing one bit changes log32.
    return [
        0xBD23B40815CD0628,
        0x3F8FC0A890FBB514,
        0x3F9F829B1E780B98,
        0x3FA77458F532C948,
        0x3FAF0A30C2114EF2,
        0x3FB341D793BBC7F7,
        0x3FB6F0D28D256172,
        0x3FBA926D3A6ACB89,
        0x3FBE2707722AE90C,
        0x3FC0D77E7A90896C,
        0x3FC29552F6FFF036,
        0x3FC44D2B6C5B7831,
        0x3FC5FF306EE78EE7,
        0x3FC7AB890410D41C,
        0x3FC9525A9E3451C7,
        0x3FCAF3C94ED0BB06,
        0x3FCC8FF7C59A9535,
        0x3FCE27076D5AEDF9,
        0x3FCFB9186B5E393E,
        0x3FD0A324E38B8E6D,
        0x3FD1675CACABA398,
        0x3FD22941FC0F76EF,
        0x3FD2E8E2BC311ABA,
        0x3FD3A64C56B14373,
        0x3FD4618BC31C5C4C,
        0x3FD51AAD874DF5B7,
        0x3FD5D1BDBEA80754,
        0x3FD686C81D331238,
        0x3FD739D7F6DBCD90,
        0x3FD7EAF83C82AD4D,
        0x3FD89A3385813FE4,
        0x3FD947941AA91484,
        0x3FD9F323EDBF95D5,
        0x3FDA9CEC9A4205D3,
        0x3FDB44F77C5C8CEC,
        0x3FDBEB4D9EA71905,
        0x3FDC8FF7C69A97AB,
        0x3FDD32FE7F38E95F,
        0x3FDDD46A0501C22A,
        0x3FDE7442617E8511,
        0x3FDF128F5EAF0476,
        0x3FDFAF588DD8F0A8,
        0x3FE02552A5EDCFC4,
        0x3FE0723E5C64DE05,
        0x3FE0BE72E3852947,
        0x3FE109F39D554B5C,
        0x3FE154C3D2C4D4AE,
        0x3FE19EE6B38BC834,
        0x3FE1E85F5EF03F95,
        0x3FE23130D7FABE07,
        0x3FE2795E1219AFE0,
        0x3FE2C0E9EC9C8D50,
        0x3FE307D7337F0F83,
        0x3FE34E289CB4E098,
        0x3FE393E0D42E28DE,
        0x3FE3D9026AD555BF,
        0x3FE41D8FE8667173,
        0x3FE4618BC1EC5D87,
        0x3FE4A4F85D303D80,
        0x3FE4E7D8127F5A75,
        0x3FE52A2D26DBC470,
        0x3FE56BF9D597F25E,
        0x3FE5AD404CB59DF2,
        0x3FE5EE02A928153A,
        0x3FE62E42FEFA38B4,
    ]


def _fast_polynomial_bits() -> List[UInt64]:
    return [0x3FF00000006342EA, 0xBFE0001F7FDC3977, 0x3FD554A4E5CAE9CF]


def _refinement_polynomial_bits() -> List[UInt64]:
    return [
        0xBFE0000000000000,
        0x3FD55555555571CA,
        0xBFD0000000002D85,
        0x3FC9999987D0C963,
        0xBFC555554059A8BB,
        0x3FC24AEBCF71A38F,
        0xBFC001C73915D758,
    ]


@no_inline
def _multiply64(left: Float64, right: Float64) -> Float64:
    return left * right


@no_inline
def _add64(left: Float64, right: Float64) -> Float64:
    return left + right


@no_inline
def _subtract64(left: Float64, right: Float64) -> Float64:
    return left - right


@no_inline
def _subtract32(left: Float32, right: Float32) -> Float32:
    return left - right


def _leading_zero_count(value: UInt32) -> UInt32:
    var shifted = value
    var count = UInt32(0)
    while (shifted & UInt32(0x80000000)) == 0:
        shifted <<= UInt32(1)
        count += 1
    return count


def _normalize(value_bits: UInt32) -> UInt32:
    if value_bits >= UInt32(1 << 23):
        return value_bits
    var shift = _leading_zero_count(value_bits) - UInt32(8)
    return (value_bits << shift) - (shift << UInt32(23))


struct _CoreMathLogarithm(Movable):
    """Retain exact CORE-MATH tables once for one strict provider."""

    var _reciprocal_bits: List[UInt64]
    var _logarithm_bits: List[UInt64]
    var _fast_bits: List[UInt64]
    var _refinement_bits: List[UInt64]

    def __init__(out self):
        self._reciprocal_bits = _reciprocal_table_bits()
        self._logarithm_bits = _logarithm_table_bits()
        self._fast_bits = _fast_polynomial_bits()
        self._refinement_bits = _refinement_polynomial_bits()

    def logarithm(self, value: Float32) raises RandomInputError -> Float32:
        var value_bits = bitcast[DType.uint32](value)
        if (
            value_bits == 0
            or (value_bits & UInt32(0x80000000)) != 0
            or value_bits >= UInt32(0x7F800000)
        ):
            raise RandomInputError.strict_normal_math_input_invalid
        var normalized_bits = _normalize(value_bits)
        if normalized_bits == UInt32(127 << 23):
            return 0
        return self._approximate(value, normalized_bits)

    def _approximate(self, value: Float32, normalized_bits: UInt32) -> Float32:
        var mantissa = normalized_bits & UInt32((1 << 23) - 1)
        var table_index = Int((mantissa + UInt32(1 << 16)) >> UInt32(17))
        var exponent = (
            bitcast[DType.int32](normalized_bits) >> Int32(23)
        ) - Int32(127)
        var reduced_bits = (
            UInt64(mantissa) | (UInt64(1023) << UInt64(23))
        ) << UInt64(29)
        var reduced = _subtract64(
            _multiply64(
                bitcast[DType.float64](reduced_bits),
                bitcast[DType.float64](self._reciprocal_bits[table_index]),
            ),
            1,
        )
        var reduced_squared = _multiply64(reduced, reduced)
        var exponent_and_table = _add64(
            _multiply64(
                Float64(exponent),
                bitcast[DType.float64](UInt64(0x3FE62E42FEFA39EF)),
            ),
            bitcast[DType.float64](self._logarithm_bits[table_index]),
        )
        var linear = _add64(
            exponent_and_table,
            _multiply64(reduced, bitcast[DType.float64](self._fast_bits[0])),
        )
        var quadratic = _multiply64(
            reduced_squared,
            _add64(
                bitcast[DType.float64](self._fast_bits[1]),
                _multiply64(
                    reduced, bitcast[DType.float64](self._fast_bits[2])
                ),
            ),
        )
        var approximation = _add64(linear, quadratic)
        var upper = Float32(approximation)
        var lower = Float32(
            _add64(
                approximation,
                bitcast[DType.float64](UInt64(0x3DEF060000000000)),
            )
        )
        if bitcast[DType.uint32](upper) == bitcast[DType.uint32](lower):
            return upper
        return self._refine(
            value, exponent, table_index, reduced, reduced_squared
        )

    def _refine(
        self,
        value: Float32,
        exponent: Int32,
        table_index: Int,
        reduced: Float64,
        reduced_squared: Float64,
    ) -> Float32:
        var first_pair = _add64(
            bitcast[DType.float64](self._refinement_bits[0]),
            _multiply64(
                reduced, bitcast[DType.float64](self._refinement_bits[1])
            ),
        )
        var second_pair = _add64(
            bitcast[DType.float64](self._refinement_bits[2]),
            _multiply64(
                reduced, bitcast[DType.float64](self._refinement_bits[3])
            ),
        )
        var final_group = _add64(
            _add64(
                bitcast[DType.float64](self._refinement_bits[4]),
                _multiply64(
                    reduced,
                    bitcast[DType.float64](self._refinement_bits[5]),
                ),
            ),
            _multiply64(
                reduced_squared,
                bitcast[DType.float64](self._refinement_bits[6]),
            ),
        )
        var nested = _add64(
            second_pair, _multiply64(reduced_squared, final_group)
        )
        var polynomial = _add64(
            first_pair, _multiply64(reduced_squared, nested)
        )
        var refinement = _multiply64(reduced_squared, polynomial)
        var distance_bits = bitcast[DType.uint32](
            _subtract32(value, 1)
        ) & UInt32(0x7FFFFFFF)
        if bitcast[DType.float32](distance_bits) < bitcast[DType.float32](
            UInt32(0x3A800000)
        ):
            return Float32(_add64(reduced, refinement))
        refinement = _subtract64(
            refinement,
            _multiply64(
                bitcast[DType.float64](UInt64(0x3CE0CA86C3898D00)),
                Float64(exponent),
            ),
        )
        refinement = _add64(refinement, reduced)
        refinement = _add64(
            refinement,
            _subtract64(
                bitcast[DType.float64](self._logarithm_bits[table_index]),
                bitcast[DType.float64](self._logarithm_bits[0]),
            ),
        )
        return _finish_refinement(exponent, refinement)


def _finish_refinement(exponent: Int32, refinement: Float64) -> Float32:
    var exponent_contribution = _multiply64(
        Float64(exponent),
        bitcast[DType.float64](UInt64(0x3FE62E42FEFA3A00)),
    )
    var approximation = _add64(exponent_contribution, refinement)
    var upper = Float32(approximation)
    if (
        bitcast[DType.uint64](approximation)
        & ((UInt64(1) << UInt64(28)) - UInt64(1))
    ) == 0:
        var residual = _add64(
            _subtract64(exponent_contribution, approximation), refinement
        )
        approximation = _add64(
            approximation, _multiply64(residual, Float64(64))
        )
        upper = Float32(approximation)
    return upper
