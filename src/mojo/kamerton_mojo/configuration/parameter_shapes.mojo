"""Strong configuration-owned GRAPH-001 parameter-shape values."""

from kamerton_mojo.configuration.errors import ConfigurationError


comptime _MAXIMUM_BLOCK_ORDINAL = Int32(99999999)


@fieldwise_init
struct ParameterKind(Equatable, ImplicitlyCopyable):
    """One closed GRAPH-001 parameter kind."""

    var _code: UInt8

    comptime matrix_weight = ParameterKind(_code=0)
    comptime normalization_scale = ParameterKind(_code=1)
    comptime bias = ParameterKind(_code=2)

    @staticmethod
    def from_identifier(value: String) raises ConfigurationError -> Self:
        if value == "matrix_weight":
            return Self.matrix_weight
        if value == "normalization_scale":
            return Self.normalization_scale
        if value == "bias":
            return Self.bias
        raise ConfigurationError.syntax

    def identifier(self) -> String:
        if self == Self.matrix_weight:
            return "matrix_weight"
        if self == Self.normalization_scale:
            return "normalization_scale"
        if self == Self.bias:
            return "bias"
        return "unknown_parameter_kind"


@fieldwise_init
struct GraphParameterRole(Equatable, ImplicitlyCopyable):
    """One closed GRAPH-001 parameter role."""

    var _code: UInt8

    comptime input_projection_weight = GraphParameterRole(_code=0)
    comptime block_normalization_scale = GraphParameterRole(_code=1)
    comptime block_up_projection_weight = GraphParameterRole(_code=2)
    comptime block_gate_projection_weight = GraphParameterRole(_code=3)
    comptime block_down_projection_weight = GraphParameterRole(_code=4)
    comptime final_normalization_scale = GraphParameterRole(_code=5)
    comptime output_projection_weight = GraphParameterRole(_code=6)
    comptime output_projection_bias = GraphParameterRole(_code=7)

    @staticmethod
    def from_identifier(value: String) raises ConfigurationError -> Self:
        if value == "input_projection_weight":
            return Self.input_projection_weight
        if value == "block_normalization_scale":
            return Self.block_normalization_scale
        if value == "block_up_projection_weight":
            return Self.block_up_projection_weight
        if value == "block_gate_projection_weight":
            return Self.block_gate_projection_weight
        if value == "block_down_projection_weight":
            return Self.block_down_projection_weight
        if value == "final_normalization_scale":
            return Self.final_normalization_scale
        if value == "output_projection_weight":
            return Self.output_projection_weight
        if value == "output_projection_bias":
            return Self.output_projection_bias
        raise ConfigurationError.syntax

    def identifier(self) -> String:
        if self == Self.input_projection_weight:
            return "input_projection_weight"
        if self == Self.block_normalization_scale:
            return "block_normalization_scale"
        if self == Self.block_up_projection_weight:
            return "block_up_projection_weight"
        if self == Self.block_gate_projection_weight:
            return "block_gate_projection_weight"
        if self == Self.block_down_projection_weight:
            return "block_down_projection_weight"
        if self == Self.final_normalization_scale:
            return "final_normalization_scale"
        if self == Self.output_projection_weight:
            return "output_projection_weight"
        if self == Self.output_projection_bias:
            return "output_projection_bias"
        return "unknown_graph_parameter_role"

    def is_block_role(self) -> Bool:
        return (
            self == Self.block_normalization_scale
            or self == Self.block_up_projection_weight
            or self == Self.block_gate_projection_weight
            or self == Self.block_down_projection_weight
        )


def _matches_suffix(value: String, offset: Int, suffix: String) -> Bool:
    var value_bytes = value.as_bytes()
    var suffix_bytes = suffix.as_bytes()
    if len(value_bytes) != offset + len(suffix_bytes):
        return False
    for index in range(len(suffix_bytes)):
        if value_bytes[offset + index] != suffix_bytes[index]:
            return False
    return True


def _parse_block_ordinal(value: String) raises ConfigurationError -> Int32:
    var bytes = value.as_bytes()
    var prefix = String("blocks.").as_bytes()
    if len(bytes) < 17:
        raise ConfigurationError.syntax
    for index in range(len(prefix)):
        if bytes[index] != prefix[index]:
            raise ConfigurationError.syntax
    var ordinal = Int32(0)
    for index in range(7, 15):
        var digit = bytes[index]
        if digit < 48 or digit > 57:
            raise ConfigurationError.syntax
        ordinal = ordinal * 10 + Int32(digit - 48)
    if bytes[15] != 46:
        raise ConfigurationError.syntax
    if not (
        _matches_suffix(value, 16, "normalization_scale")
        or _matches_suffix(value, 16, "up_projection.weight")
        or _matches_suffix(value, 16, "gate_projection.weight")
        or _matches_suffix(value, 16, "down_projection.weight")
    ):
        raise ConfigurationError.syntax
    return ordinal


def _validate_parameter_name(value: String) raises ConfigurationError:
    if (
        value == "input_projection.weight"
        or value == "final_normalization.normalization_scale"
        or value == "output_projection.weight"
        or value == "output_projection.bias"
    ):
        return
    _ = _parse_block_ordinal(value)


struct ParameterName(Movable):
    """One validated canonical GRAPH-001 parameter name."""

    var _canonical_name: String

    def __init__(out self, canonical_name: String) raises ConfigurationError:
        _validate_parameter_name(canonical_name)
        self._canonical_name = canonical_name

    def copy(self) raises ConfigurationError -> Self:
        return Self(self._canonical_name)

    def canonical_name(self) -> String:
        return self._canonical_name


struct TensorShape(Movable):
    """One immutable rank-zero-through-eight shape and checked element count."""

    var _dimensions: List[UInt64]
    var _checked_element_count: UInt64

    def __init__(out self, dimensions: List[UInt64]) raises ConfigurationError:
        if len(dimensions) > 8:
            raise ConfigurationError.semantic
        var element_count = UInt64(1)
        for dimension in dimensions:
            if dimension == 0 or element_count > UInt64.MAX // dimension:
                raise ConfigurationError.semantic
            element_count *= dimension
        self._dimensions = dimensions.copy()
        self._checked_element_count = element_count

    def copy(self) raises ConfigurationError -> Self:
        return Self(self._dimensions)

    def rank(self) -> UInt8:
        return UInt8(len(self._dimensions))

    def dimensions(self) -> List[UInt64]:
        return self._dimensions.copy()

    def checked_element_count(self) -> UInt64:
        return self._checked_element_count


def _ascii_digit(value: Int32) -> String:
    if value == 0:
        return "0"
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    if value == 3:
        return "3"
    if value == 4:
        return "4"
    if value == 5:
        return "5"
    if value == 6:
        return "6"
    if value == 7:
        return "7"
    if value == 8:
        return "8"
    return "9"


def _block_name(
    block_ordinal: Int32, suffix: String
) raises ConfigurationError -> String:
    if block_ordinal < 0 or block_ordinal > _MAXIMUM_BLOCK_ORDINAL:
        raise ConfigurationError.semantic
    var canonical_name = String("blocks.")
    var divisor = Int32(10000000)
    for _ in range(8):
        canonical_name += _ascii_digit((block_ordinal // divisor) % 10)
        divisor //= 10
    canonical_name += "."
    canonical_name += suffix
    return canonical_name


def _expected_descriptor_contract(
    role: GraphParameterRole, block_ordinal: Optional[Int32]
) raises ConfigurationError -> Tuple[String, ParameterKind, UInt8]:
    if role.is_block_role():
        if not block_ordinal:
            raise ConfigurationError.semantic
        return _expected_block_descriptor_contract(role, block_ordinal.value())
    if block_ordinal:
        raise ConfigurationError.semantic
    return _expected_global_descriptor_contract(role)


def _expected_global_descriptor_contract(
    role: GraphParameterRole,
) raises ConfigurationError -> Tuple[String, ParameterKind, UInt8]:
    if role == GraphParameterRole.input_projection_weight:
        return ("input_projection.weight", ParameterKind.matrix_weight, 2)
    if role == GraphParameterRole.final_normalization_scale:
        return (
            "final_normalization.normalization_scale",
            ParameterKind.normalization_scale,
            1,
        )
    if role == GraphParameterRole.output_projection_weight:
        return ("output_projection.weight", ParameterKind.matrix_weight, 2)
    if role == GraphParameterRole.output_projection_bias:
        return ("output_projection.bias", ParameterKind.bias, 1)
    raise ConfigurationError.semantic


def _expected_block_descriptor_contract(
    role: GraphParameterRole, ordinal: Int32
) raises ConfigurationError -> Tuple[String, ParameterKind, UInt8]:
    if role == GraphParameterRole.block_normalization_scale:
        return (
            _block_name(ordinal, "normalization_scale"),
            ParameterKind.normalization_scale,
            1,
        )
    if role == GraphParameterRole.block_up_projection_weight:
        return (
            _block_name(ordinal, "up_projection.weight"),
            ParameterKind.matrix_weight,
            2,
        )
    if role == GraphParameterRole.block_gate_projection_weight:
        return (
            _block_name(ordinal, "gate_projection.weight"),
            ParameterKind.matrix_weight,
            2,
        )
    if role == GraphParameterRole.block_down_projection_weight:
        return (
            _block_name(ordinal, "down_projection.weight"),
            ParameterKind.matrix_weight,
            2,
        )
    raise ConfigurationError.semantic


struct ParameterShapeDescriptor(Movable):
    """One validated five-field GRAPH-001 parameter-shape descriptor."""

    var _name: ParameterName
    var _shape: TensorShape
    var _kind: ParameterKind
    var _graph_role: GraphParameterRole
    var _block_ordinal: Optional[Int32]

    def __init__(
        out self,
        var name: ParameterName,
        var shape: TensorShape,
        kind: ParameterKind,
        graph_role: GraphParameterRole,
        block_ordinal: Optional[Int32],
    ) raises ConfigurationError:
        var expected = _expected_descriptor_contract(graph_role, block_ordinal)
        if (
            name.canonical_name() != expected[0]
            or kind != expected[1]
            or shape.rank() != expected[2]
        ):
            raise ConfigurationError.semantic
        self._name = name^
        self._shape = shape^
        self._kind = kind
        self._graph_role = graph_role
        self._block_ordinal = block_ordinal

    def canonical_name(self) -> String:
        return self._name.canonical_name()

    def name(self) raises ConfigurationError -> ParameterName:
        return self._name.copy()

    def shape(self) raises ConfigurationError -> TensorShape:
        return self._shape.copy()

    def kind(self) -> ParameterKind:
        return self._kind

    def graph_role(self) -> GraphParameterRole:
        return self._graph_role

    def has_block_ordinal(self) -> Bool:
        return Bool(self._block_ordinal)

    def block_ordinal(self) raises ConfigurationError -> Int32:
        if not self._block_ordinal:
            raise ConfigurationError.semantic
        return self._block_ordinal.value()


def _descriptor(
    canonical_name: String,
    dimensions: List[UInt64],
    kind: ParameterKind,
    graph_role: GraphParameterRole,
    block_ordinal: Optional[Int32],
) raises ConfigurationError -> ParameterShapeDescriptor:
    var name = ParameterName(canonical_name)
    var shape = TensorShape(dimensions)
    return ParameterShapeDescriptor(
        name^, shape^, kind, graph_role, block_ordinal
    )
