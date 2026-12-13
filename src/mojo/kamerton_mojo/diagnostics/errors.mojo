"""Stable typed refusals for authenticated diagnostic inspection."""


@fieldwise_init
struct DiagnosticError(Equatable, ImplicitlyCopyable):
    """One failure before a complete immutable inspection is published."""

    var _variant: UInt8

    comptime invalid_identity = DiagnosticError(_variant=1)
    comptime invalid_snapshot_value = DiagnosticError(_variant=2)
    comptime invalid_snapshot_shape = DiagnosticError(_variant=3)
    comptime invalid_optimizer_state = DiagnosticError(_variant=4)
    comptime snapshot_mismatch = DiagnosticError(_variant=5)
    comptime subject_resource_bound = DiagnosticError(_variant=6)
    comptime parameter_plan_mismatch = DiagnosticError(_variant=7)
    comptime snapshot_source_refused = DiagnosticError(_variant=8)
    comptime invalid_formula_result = DiagnosticError(_variant=9)
    comptime invalid_reset_policy = DiagnosticError(_variant=10)
    comptime invalid_reset_selection = DiagnosticError(_variant=11)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        return self._identifier_group_one()

    def _identifier_group_zero(self) -> String:
        if self == Self.invalid_identity:
            return "invalid_identity"
        if self == Self.invalid_snapshot_value:
            return "invalid_snapshot_value"
        if self == Self.invalid_snapshot_shape:
            return "invalid_snapshot_shape"
        if self == Self.invalid_optimizer_state:
            return "invalid_optimizer_state"
        if self == Self.snapshot_mismatch:
            return "snapshot_mismatch"
        if self == Self.subject_resource_bound:
            return "subject_resource_bound"
        if self == Self.parameter_plan_mismatch:
            return "parameter_plan_mismatch"
        return "unknown_diagnostic_error"

    def _identifier_group_one(self) -> String:
        if self == Self.snapshot_source_refused:
            return "snapshot_source_refused"
        if self == Self.invalid_formula_result:
            return "invalid_formula_result"
        if self == Self.invalid_reset_policy:
            return "invalid_reset_policy"
        if self == Self.invalid_reset_selection:
            return "invalid_reset_selection"
        return "unknown_diagnostic_error"
