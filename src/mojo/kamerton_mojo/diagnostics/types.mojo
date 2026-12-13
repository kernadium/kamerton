"""Closed immutable values and narrow read-only ports for diagnostics."""

from kamerton_mojo.diagnostics.errors import DiagnosticError


comptime DIAGNOSTIC_FIELD_CONTRACT_ID = "kamerton:diagnostics-raw-fields:1.0"
# Execution dependency, not a portability promise: raw-v1's stable sigmoid uses
# the host C ABI `exp(double)` route. NUMERICS-001 rejects an owned exact-exp
# substitute and requires the resolved route to remain visible.
comptime DIAGNOSTIC_SCALAR_EXPONENTIAL_DEPENDENCY = "host_c_abi:exp:binary64"


@fieldwise_init
struct DiagnosticLevel(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime per_neuron = DiagnosticLevel(_code=0)
    comptime per_weight_block = DiagnosticLevel(_code=1)
    comptime per_layer = DiagnosticLevel(_code=2)

    def identifier(self) -> String:
        if self == Self.per_neuron:
            return "per_neuron"
        if self == Self.per_weight_block:
            return "per_weight_block"
        return "per_layer"


@fieldwise_init
struct DiagnosticProvenanceClass(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime engine_snapshot = DiagnosticProvenanceClass(_code=0)
    comptime optimizer_snapshot = DiagnosticProvenanceClass(_code=1)
    comptime engine_and_optimizer_snapshots = DiagnosticProvenanceClass(_code=2)

    def identifier(self) -> String:
        if self == Self.engine_snapshot:
            return "EngineSnapshot"
        if self == Self.optimizer_snapshot:
            return "OptimizerSnapshot"
        return "EngineAndOptimizerSnapshots"


@fieldwise_init
struct DiagnosticNumericKind(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime finite_number = DiagnosticNumericKind(_code=0)
    comptime unsigned_count = DiagnosticNumericKind(_code=1)

    def identifier(self) -> String:
        return "FiniteNumber" if self == Self.finite_number else "UnsignedCount"


@fieldwise_init
struct DiagnosticEvidenceDisposition(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime observed = DiagnosticEvidenceDisposition(_code=0)
    comptime no_evidence = DiagnosticEvidenceDisposition(_code=1)

    def identifier(self) -> String:
        return "Observed" if self == Self.observed else "NoEvidence"


@fieldwise_init
struct DiagnosticNeuronSignal(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime activation = DiagnosticNeuronSignal(_code=0)
    comptime gradient = DiagnosticNeuronSignal(_code=1)
    comptime gate_preactivation = DiagnosticNeuronSignal(_code=2)


@fieldwise_init
struct DiagnosticLayerSignal(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime activation = DiagnosticLayerSignal(_code=0)
    comptime activation_gradient = DiagnosticLayerSignal(_code=1)


@fieldwise_init
struct DiagnosticUnavailableReason(Equatable, ImplicitlyCopyable):
    """One structured required-cell no-evidence reason."""

    var _code: UInt8

    comptime activation_source_unavailable = DiagnosticUnavailableReason(
        _code=0
    )
    comptime gradient_source_unavailable = DiagnosticUnavailableReason(_code=1)
    comptime loss_source_unavailable = DiagnosticUnavailableReason(_code=2)
    comptime gate_source_unavailable = DiagnosticUnavailableReason(_code=3)
    comptime parameter_source_unavailable = DiagnosticUnavailableReason(_code=4)
    comptime update_source_unavailable = DiagnosticUnavailableReason(_code=5)
    comptime optimizer_moment_source_unavailable = DiagnosticUnavailableReason(
        _code=6
    )
    comptime quantization_source_unavailable = DiagnosticUnavailableReason(
        _code=7
    )

    def identifier(self) -> String:
        if self == Self.activation_source_unavailable:
            return "activation_source_unavailable"
        if self == Self.gradient_source_unavailable:
            return "gradient_source_unavailable"
        if self == Self.loss_source_unavailable:
            return "loss_source_unavailable"
        if self == Self.gate_source_unavailable:
            return "gate_source_unavailable"
        if self == Self.parameter_source_unavailable:
            return "parameter_source_unavailable"
        if self == Self.update_source_unavailable:
            return "update_source_unavailable"
        if self == Self.optimizer_moment_source_unavailable:
            return "optimizer_moment_source_unavailable"
        return "quantization_source_unavailable"

    def message(self) -> String:
        if self == Self.activation_source_unavailable:
            return (
                "The authenticated activation snapshot does not contain this "
                "required value."
            )
        if self == Self.gradient_source_unavailable:
            return (
                "The authenticated gradient snapshot does not contain this "
                "required value."
            )
        if self == Self.loss_source_unavailable:
            return (
                "The authenticated per-sample loss snapshot does not contain "
                "this required value."
            )
        if self == Self.gate_source_unavailable:
            return (
                "The authenticated gate snapshot does not contain this required"
                " value."
            )
        if self == Self.parameter_source_unavailable:
            return (
                "The authenticated parameter snapshot does not contain this "
                "required value."
            )
        if self == Self.update_source_unavailable:
            return (
                "The authenticated gradient or optimizer snapshot cannot form "
                "this hypothetical update."
            )
        if self == Self.optimizer_moment_source_unavailable:
            return (
                "The authenticated optimizer snapshot does not contain this "
                "required moment."
            )
        return (
            "This parameter is not q8-backed or its authenticated q8 codebook "
            "is unavailable."
        )


@fieldwise_init
struct DiagnosticField(Equatable, ImplicitlyCopyable):
    """One member of the closed 19-field raw-v1 registry."""

    var _code: UInt8

    comptime activation_statistics = DiagnosticField(_code=0)
    comptime gradient_statistics = DiagnosticField(_code=1)
    comptime zero_fraction = DiagnosticField(_code=2)
    comptime near_zero_fraction = DiagnosticField(_code=3)
    comptime contribution_score = DiagnosticField(_code=4)
    comptime error_correlation_score = DiagnosticField(_code=5)
    comptime gate_open_rate = DiagnosticField(_code=6)
    comptime absolute_mean = DiagnosticField(_code=7)
    comptime absolute_max = DiagnosticField(_code=8)
    comptime update_to_weight_ratio = DiagnosticField(_code=9)
    comptime moment_norms = DiagnosticField(_code=10)
    comptime quantization_error = DiagnosticField(_code=11)
    comptime activation_norm = DiagnosticField(_code=12)
    comptime gradient_norm = DiagnosticField(_code=13)
    comptime weight_norm = DiagnosticField(_code=14)
    comptime update_norm = DiagnosticField(_code=15)
    comptime dead_neuron_count = DiagnosticField(_code=16)
    comptime high_error_neuron_count = DiagnosticField(_code=17)
    comptime saturation_count = DiagnosticField(_code=18)

    @staticmethod
    def from_index(index: Int) raises DiagnosticError -> Self:
        if index < 0 or index >= 19:
            raise DiagnosticError.invalid_formula_result
        return Self(_code=UInt8(index))

    def level(self) -> DiagnosticLevel:
        if self._code <= 6:
            return DiagnosticLevel.per_neuron
        if self._code <= 11:
            return DiagnosticLevel.per_weight_block
        return DiagnosticLevel.per_layer

    def provenance_class(self) -> DiagnosticProvenanceClass:
        if (
            self == Self.update_to_weight_ratio
            or self == Self.quantization_error
            or self == Self.update_norm
        ):
            return DiagnosticProvenanceClass.engine_and_optimizer_snapshots
        if self == Self.moment_norms:
            return DiagnosticProvenanceClass.optimizer_snapshot
        return DiagnosticProvenanceClass.engine_snapshot

    def suffix(self) -> String:
        if self._code <= 6:
            return self._suffix_group_zero()
        if self._code <= 13:
            return self._suffix_group_one()
        return self._suffix_group_two()

    def _suffix_group_zero(self) -> String:
        if self == Self.activation_statistics:
            return "per_neuron.activation_statistics"
        if self == Self.gradient_statistics:
            return "per_neuron.gradient_statistics"
        if self == Self.zero_fraction:
            return "per_neuron.zero_fraction"
        if self == Self.near_zero_fraction:
            return "per_neuron.near_zero_fraction"
        if self == Self.contribution_score:
            return "per_neuron.contribution_score"
        if self == Self.error_correlation_score:
            return "per_neuron.error_correlation_score"
        if self == Self.gate_open_rate:
            return "per_neuron.gate_open_rate"
        return "per_layer.saturation_count"

    def _suffix_group_one(self) -> String:
        if self == Self.absolute_mean:
            return "per_weight_block.absolute_mean"
        if self == Self.absolute_max:
            return "per_weight_block.absolute_max"
        if self == Self.update_to_weight_ratio:
            return "per_weight_block.update_to_weight_ratio"
        if self == Self.moment_norms:
            return "per_weight_block.moment_norms"
        if self == Self.quantization_error:
            return "per_weight_block.quantization_error"
        if self == Self.activation_norm:
            return "per_layer.activation_norm"
        if self == Self.gradient_norm:
            return "per_layer.gradient_norm"
        return "per_layer.saturation_count"

    def _suffix_group_two(self) -> String:
        if self == Self.weight_norm:
            return "per_layer.weight_norm"
        if self == Self.update_norm:
            return "per_layer.update_norm"
        if self == Self.dead_neuron_count:
            return "per_layer.dead_neuron_count"
        if self == Self.high_error_neuron_count:
            return "per_layer.high_error_neuron_count"
        return "per_layer.saturation_count"

    def field_id(self) -> String:
        return "diagnostics.raw.v1." + self.suffix()

    def formula_id(self) -> String:
        return "diagnostics.formula.v1." + self.suffix()

    def component_count(self) -> UInt8:
        if self == Self.activation_statistics:
            return 4
        if self == Self.gradient_statistics:
            return 3
        if (
            self == Self.gate_open_rate
            or self == Self.absolute_mean
            or self == Self.absolute_max
            or self == Self.update_to_weight_ratio
            or self == Self.moment_norms
        ):
            return 2
        return 1

    def component_identity(self, index: UInt8) raises DiagnosticError -> String:
        if index >= self.component_count():
            raise DiagnosticError.invalid_formula_result
        if self._code <= 2:
            return self._component_identity_group_zero(index)
        if self._code <= 9:
            return self._component_identity_group_one(index)
        return self._component_identity_group_two(index)

    def _component_identity_group_zero(self, index: UInt8) -> String:
        if self == Self.activation_statistics:
            if index == 0:
                return "activation_mean"
            if index == 1:
                return "activation_std"
            if index == 2:
                return "activation_min"
            return "activation_max"
        if self == Self.gradient_statistics:
            if index == 0:
                return "gradient_mean"
            if index == 1:
                return "gradient_std"
            return "gradient_norm"
        if self == Self.zero_fraction:
            return "zero_fraction"
        return "saturation_count"

    def _component_identity_group_one(self, index: UInt8) -> String:
        if self == Self.near_zero_fraction:
            return "near_zero_fraction"
        if self == Self.contribution_score:
            return "contribution_score"
        if self == Self.error_correlation_score:
            return "error_correlation_score"
        if self == Self.gate_open_rate:
            return "gate_open_rate" if index == 0 else "mean_sigmoid_gate"
        if self == Self.absolute_mean:
            return "weight_abs_mean" if index == 0 else "gradient_abs_mean"
        if self == Self.absolute_max:
            return "weight_abs_max" if index == 0 else "gradient_abs_max"
        if self == Self.update_to_weight_ratio:
            return "update_abs_mean" if index == 0 else "update_to_weight_ratio"
        return "saturation_count"

    def _component_identity_group_two(self, index: UInt8) -> String:
        if self == Self.moment_norms:
            return "adamw_m_norm" if index == 0 else "adamw_v_norm"
        if self == Self.quantization_error:
            return "normalized_mean_round_trip_error"
        if self == Self.activation_norm:
            return "activation_norm"
        if self == Self.gradient_norm:
            return "gradient_norm"
        if self == Self.weight_norm:
            return "weight_norm"
        if self == Self.update_norm:
            return "update_norm"
        if self == Self.dead_neuron_count:
            return "dead_neuron_count"
        if self == Self.high_error_neuron_count:
            return "high_error_neuron_count"
        return "saturation_count"

    def component_kind(
        self, index: UInt8
    ) raises DiagnosticError -> DiagnosticNumericKind:
        _ = self.component_identity(index)
        if self._code >= 16:
            return DiagnosticNumericKind.unsigned_count
        return DiagnosticNumericKind.finite_number
