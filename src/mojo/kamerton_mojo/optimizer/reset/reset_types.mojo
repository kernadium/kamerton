"""Immutable optimizer reset coordinates, selections and governing identities."""

comptime _RESET_CONFIGURATION_IDENTITY = "kamerton:configuration:1.0"
comptime _RESET_MATERIAL_PROVIDER_IDENTITY = (
    "kamerton:reset-material-provider:1.0"
)
comptime _RESET_MATERIAL_ROUTE_IDENTITY = (
    "kamerton:prng:neuron-reset-weight-slices:1"
)


@fieldwise_init
struct OptimizerResetCoordinate(Equatable, ImplicitlyCopyable):
    """One zero-based GRAPH-001 gated-intermediate coordinate."""

    var _block_number: UInt64
    var _intermediate_index: UInt64

    def block_number(self) -> UInt64:
        return self._block_number

    def intermediate_index(self) -> UInt64:
        return self._intermediate_index


@fieldwise_init
struct OptimizerResetSelection(Equatable, ImplicitlyCopyable):
    """One coordinate bound to its exact cohort and next reset generation."""

    var _coordinate: OptimizerResetCoordinate
    var _update_cohort_ordinal: UInt64
    var _neuron_reset_generation: UInt32

    def coordinate(self) -> OptimizerResetCoordinate:
        return self._coordinate

    def update_cohort_ordinal(self) -> UInt64:
        return self._update_cohort_ordinal

    def neuron_reset_generation(self) -> UInt32:
        return self._neuron_reset_generation


@fieldwise_init
struct OptimizerResetTensorAxis(Equatable, ImplicitlyCopyable):
    """One closed row-or-column reset-slice axis."""

    var _code: UInt8

    comptime row = OptimizerResetTensorAxis(_code=0)
    comptime column = OptimizerResetTensorAxis(_code=1)

    def identifier(self) -> String:
        return "row" if self == Self.row else "column"
