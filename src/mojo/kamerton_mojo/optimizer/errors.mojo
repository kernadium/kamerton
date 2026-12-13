"""Stable typed refusals for optimizer-state construction."""


@fieldwise_init
struct OptimizerStateError(Equatable, ImplicitlyCopyable):
    """One refusal before a complete fresh optimizer state is published."""

    var _variant: UInt8

    comptime configuration = OptimizerStateError(_variant=1)
    comptime parameter_source_unavailable = OptimizerStateError(_variant=2)
    comptime invalid_parameter_generation_id = OptimizerStateError(_variant=3)
    comptime parameter_plan_mismatch = OptimizerStateError(_variant=4)
    comptime parameter_source_changed = OptimizerStateError(_variant=5)
    comptime nonfinite_parameter_value = OptimizerStateError(_variant=6)
    comptime extent_unrepresentable = OptimizerStateError(_variant=7)
    comptime allocation_failed = OptimizerStateError(_variant=8)
    comptime state_representation_mismatch = OptimizerStateError(_variant=9)
    comptime index_out_of_range = OptimizerStateError(_variant=10)
    comptime invalid_configuration_sha256 = OptimizerStateError(_variant=11)
    comptime payload_extent_out_of_bounds = OptimizerStateError(_variant=12)
    comptime invalid_descriptor_sha256 = OptimizerStateError(_variant=13)
    comptime descriptor_byte_count_mismatch = OptimizerStateError(_variant=14)
    comptime descriptor_authentication_failed = OptimizerStateError(_variant=15)
    comptime invalid_descriptor = OptimizerStateError(_variant=16)
    comptime configuration_mismatch = OptimizerStateError(_variant=17)
    comptime optimizer_variant_mismatch = OptimizerStateError(_variant=18)
    comptime parameter_generation_mismatch = OptimizerStateError(_variant=19)
    comptime state_tensorpack_byte_count_mismatch = OptimizerStateError(
        _variant=20
    )
    comptime neuron_reset_ledger_byte_count_mismatch = OptimizerStateError(
        _variant=21
    )
    comptime neuron_reset_ledger_authentication_failed = OptimizerStateError(
        _variant=22
    )
    comptime invalid_neuron_reset_ledger = OptimizerStateError(_variant=23)
    comptime invalid_state_tensorpack = OptimizerStateError(_variant=24)
    comptime state_inventory_mismatch = OptimizerStateError(_variant=25)
    comptime nonfinite_state_value = OptimizerStateError(_variant=26)
    comptime invalid_state_value = OptimizerStateError(_variant=27)
    comptime invalid_reset_authority = OptimizerStateError(_variant=30)
    comptime invalid_reset_selection = OptimizerStateError(_variant=31)
    comptime reset_generation_exhausted = OptimizerStateError(_variant=32)
    comptime reset_material_provider_refused = OptimizerStateError(_variant=33)
    comptime invalid_reset_material = OptimizerStateError(_variant=34)
    comptime parameter_transaction_refused = OptimizerStateError(_variant=35)
    comptime parameter_generation_unchanged = OptimizerStateError(_variant=36)
    comptime gradient_source_unavailable = OptimizerStateError(_variant=38)
    comptime invalid_gradient_generation_id = OptimizerStateError(_variant=39)
    comptime gradient_plan_mismatch = OptimizerStateError(_variant=40)
    comptime gradient_source_changed = OptimizerStateError(_variant=41)
    comptime nonfinite_gradient_value = OptimizerStateError(_variant=42)
    comptime invalid_freeze_selection = OptimizerStateError(_variant=43)
    comptime update_count_overflow = OptimizerStateError(_variant=44)
    comptime nonfinite_update_value = OptimizerStateError(_variant=45)
    comptime incompatible_model_sha256 = OptimizerStateError(_variant=47)
    comptime incompatible_optimizer_variant = OptimizerStateError(_variant=48)
    comptime incompatible_master_dtype = OptimizerStateError(_variant=49)
    comptime incompatible_beta_one = OptimizerStateError(_variant=50)
    comptime incompatible_beta_two = OptimizerStateError(_variant=51)

    def compatibility_mismatch_field(self) -> String:
        if self == Self.incompatible_model_sha256:
            return "model_sha256"
        if self == Self.incompatible_optimizer_variant:
            return "optimizer_variant"
        if self == Self.incompatible_master_dtype:
            return "master_dtype"
        if self == Self.incompatible_beta_one:
            return "beta_one"
        if self == Self.incompatible_beta_two:
            return "beta_two"
        return ""

    def identifier(self) -> String:
        var field = self.compatibility_mismatch_field()
        if field != "":
            return "incompatible_optimizer_state:" + field
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        if self._variant <= 14:
            return self._identifier_group_one()
        if self._variant <= 21:
            return self._identifier_group_two()
        if self._variant <= 30:
            return self._identifier_group_three()
        if self._variant <= 38:
            return self._identifier_group_four()
        return self._identifier_group_five()

    def _identifier_group_zero(self) -> String:
        if self == Self.configuration:
            return "configuration"
        if self == Self.parameter_source_unavailable:
            return "parameter_source_unavailable"
        if self == Self.invalid_parameter_generation_id:
            return "invalid_parameter_generation_id"
        if self == Self.parameter_plan_mismatch:
            return "parameter_plan_mismatch"
        if self == Self.parameter_source_changed:
            return "parameter_source_changed"
        if self == Self.nonfinite_parameter_value:
            return "nonfinite_parameter_value"
        if self == Self.extent_unrepresentable:
            return "extent_unrepresentable"
        return "unknown_optimizer_state_error"

    def _identifier_group_one(self) -> String:
        if self == Self.allocation_failed:
            return "allocation_failed"
        if self == Self.state_representation_mismatch:
            return "state_representation_mismatch"
        if self == Self.index_out_of_range:
            return "index_out_of_range"
        if self == Self.invalid_configuration_sha256:
            return "invalid_configuration_sha256"
        if self == Self.payload_extent_out_of_bounds:
            return "payload_extent_out_of_bounds"
        if self == Self.invalid_descriptor_sha256:
            return "invalid_descriptor_sha256"
        if self == Self.descriptor_byte_count_mismatch:
            return "descriptor_byte_count_mismatch"
        return "unknown_optimizer_state_error"

    def _identifier_group_two(self) -> String:
        if self == Self.descriptor_authentication_failed:
            return "descriptor_authentication_failed"
        if self == Self.invalid_descriptor:
            return "invalid_descriptor"
        if self == Self.configuration_mismatch:
            return "configuration_mismatch"
        if self == Self.optimizer_variant_mismatch:
            return "optimizer_variant_mismatch"
        if self == Self.parameter_generation_mismatch:
            return "parameter_generation_mismatch"
        if self == Self.state_tensorpack_byte_count_mismatch:
            return "state_tensorpack_byte_count_mismatch"
        if self == Self.neuron_reset_ledger_byte_count_mismatch:
            return "neuron_reset_ledger_byte_count_mismatch"
        return "unknown_optimizer_state_error"

    def _identifier_group_three(self) -> String:
        if self == Self.neuron_reset_ledger_authentication_failed:
            return "neuron_reset_ledger_authentication_failed"
        if self == Self.invalid_neuron_reset_ledger:
            return "invalid_neuron_reset_ledger"
        if self == Self.invalid_state_tensorpack:
            return "invalid_state_tensorpack"
        if self == Self.state_inventory_mismatch:
            return "state_inventory_mismatch"
        if self == Self.nonfinite_state_value:
            return "nonfinite_state_value"
        if self == Self.invalid_state_value:
            return "invalid_state_value"
        if self == Self.invalid_reset_authority:
            return "invalid_reset_authority"
        return "unknown_optimizer_state_error"

    def _identifier_group_four(self) -> String:
        if self == Self.invalid_reset_selection:
            return "invalid_reset_selection"
        if self == Self.reset_generation_exhausted:
            return "reset_generation_exhausted"
        if self == Self.reset_material_provider_refused:
            return "reset_material_provider_refused"
        if self == Self.invalid_reset_material:
            return "invalid_reset_material"
        if self == Self.parameter_transaction_refused:
            return "parameter_transaction_refused"
        if self == Self.parameter_generation_unchanged:
            return "parameter_generation_unchanged"
        if self == Self.gradient_source_unavailable:
            return "gradient_source_unavailable"
        return "unknown_optimizer_state_error"

    def _identifier_group_five(self) -> String:
        if self == Self.invalid_gradient_generation_id:
            return "invalid_gradient_generation_id"
        if self == Self.gradient_plan_mismatch:
            return "gradient_plan_mismatch"
        if self == Self.gradient_source_changed:
            return "gradient_source_changed"
        if self == Self.nonfinite_gradient_value:
            return "nonfinite_gradient_value"
        if self == Self.invalid_freeze_selection:
            return "invalid_freeze_selection"
        if self == Self.update_count_overflow:
            return "update_count_overflow"
        if self == Self.nonfinite_update_value:
            return "nonfinite_update_value"
        return "unknown_optimizer_state_error"
