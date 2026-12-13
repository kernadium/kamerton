"""Closed resident execution errors for MAX GPU kernel launch admission."""


@fieldwise_init
struct MaxGpuExecutionError(Equatable, ImplicitlyCopyable):
    """Closed preflight and postflight failures for this backend atom."""

    var _variant: UInt8

    comptime invalid_dimension = MaxGpuExecutionError(_variant=1)
    comptime extent_overflow = MaxGpuExecutionError(_variant=2)
    comptime input_count_mismatch = MaxGpuExecutionError(_variant=3)
    comptime non_finite = MaxGpuExecutionError(_variant=4)
    comptime unsupported_backend = MaxGpuExecutionError(_variant=5)
    comptime invalid_launch_geometry = MaxGpuExecutionError(_variant=6)

    def identifier(self) -> String:
        if self == Self.invalid_dimension:
            return "invalid_dimension"
        if self == Self.extent_overflow:
            return "extent_overflow"
        if self == Self.input_count_mismatch:
            return "input_count_mismatch"
        if self == Self.non_finite:
            return "non_finite"
        if self == Self.unsupported_backend:
            return "unsupported_backend"
        if self == Self.invalid_launch_geometry:
            return "invalid_launch_geometry"
        return "unknown_max_gpu_execution_error"
