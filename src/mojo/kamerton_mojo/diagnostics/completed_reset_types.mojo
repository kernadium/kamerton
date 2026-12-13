"""Typed completed-reset validation identities and successful receipts."""

comptime COMPLETED_RESET_SNAPSHOT_SCHEMA = (
    "kamerton.educational-completed-reset-snapshot/v1"
)


@fieldwise_init
struct CompletedResetValidationRule(Equatable, ImplicitlyCopyable):
    """One member of the closed completed-reset refusal set."""

    var _code: UInt8

    comptime input_authentication = CompletedResetValidationRule(_code=0)
    comptime snapshot_authority = CompletedResetValidationRule(_code=1)
    comptime snapshot_inventory = CompletedResetValidationRule(_code=2)
    comptime snapshot_representation = CompletedResetValidationRule(_code=3)
    comptime snapshot_payload = CompletedResetValidationRule(_code=4)
    comptime snapshot_finite_domain = CompletedResetValidationRule(_code=5)
    comptime ledger_domain = CompletedResetValidationRule(_code=6)
    comptime event_action_identity = CompletedResetValidationRule(_code=7)
    comptime event_plan_binding = CompletedResetValidationRule(_code=8)
    comptime event_generation_binding = CompletedResetValidationRule(_code=9)
    comptime event_slice_inventory = CompletedResetValidationRule(_code=10)
    comptime event_slice_digest = CompletedResetValidationRule(_code=11)
    comptime ledger_advance = CompletedResetValidationRule(_code=12)
    comptime event_cohort_binding = CompletedResetValidationRule(_code=13)
    comptime material_replay = CompletedResetValidationRule(_code=14)
    comptime untouched_parameter = CompletedResetValidationRule(_code=15)
    comptime selected_parameter_material = CompletedResetValidationRule(
        _code=16
    )
    comptime binary32_moment_image = CompletedResetValidationRule(_code=17)
    comptime q8_moment_replay = CompletedResetValidationRule(_code=18)
    comptime q8_moment_image = CompletedResetValidationRule(_code=19)
    comptime cohort_inventory = CompletedResetValidationRule(_code=20)
    comptime cohort_values = CompletedResetValidationRule(_code=21)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._code <= 6:
            return self._identifier_group_zero()
        if self._code <= 13:
            return self._identifier_group_one()
        return self._identifier_group_two()

    def _identifier_group_zero(self) -> String:
        var prefix = String("diagnostics.completed_reset.")
        if self == Self.input_authentication:
            return prefix + "input_authentication"
        if self == Self.snapshot_authority:
            return prefix + "snapshot_authority"
        if self == Self.snapshot_inventory:
            return prefix + "snapshot_inventory"
        if self == Self.snapshot_representation:
            return prefix + "snapshot_representation"
        if self == Self.snapshot_payload:
            return prefix + "snapshot_payload"
        if self == Self.snapshot_finite_domain:
            return prefix + "snapshot_finite_domain"
        if self == Self.ledger_domain:
            return prefix + "ledger_domain"
        return prefix + "cohort_values"

    def _identifier_group_one(self) -> String:
        var prefix = String("diagnostics.completed_reset.")
        if self == Self.event_action_identity:
            return prefix + "event_action_identity"
        if self == Self.event_plan_binding:
            return prefix + "event_plan_binding"
        if self == Self.event_generation_binding:
            return prefix + "event_generation_binding"
        if self == Self.event_slice_inventory:
            return prefix + "event_slice_inventory"
        if self == Self.event_slice_digest:
            return prefix + "event_slice_digest"
        if self == Self.ledger_advance:
            return prefix + "ledger_advance"
        if self == Self.event_cohort_binding:
            return prefix + "event_cohort_binding"
        return prefix + "cohort_values"

    def _identifier_group_two(self) -> String:
        var prefix = String("diagnostics.completed_reset.")
        if self == Self.material_replay:
            return prefix + "material_replay"
        if self == Self.untouched_parameter:
            return prefix + "untouched_parameter"
        if self == Self.selected_parameter_material:
            return prefix + "selected_parameter_material"
        if self == Self.binary32_moment_image:
            return prefix + "binary32_moment_image"
        if self == Self.q8_moment_replay:
            return prefix + "q8_moment_replay"
        if self == Self.q8_moment_image:
            return prefix + "q8_moment_image"
        if self == Self.cohort_inventory:
            return prefix + "cohort_inventory"
        return prefix + "cohort_values"


@fieldwise_init
struct CompletedResetValidationError(Equatable, ImplicitlyCopyable):
    """Typed refusal carrying the exact failed postcondition."""

    var _rule: CompletedResetValidationRule

    def rule(self) -> CompletedResetValidationRule:
        return self._rule

    def identifier(self) -> String:
        return self._rule.identifier()


struct CompletedResetValidation(Movable):
    """Positive receipt published only after every postcondition succeeds."""

    var _pre_parameter_generation_id: String
    var _post_parameter_generation_id: String
    var _reset_event_sha256: String
    var _validated_selection_count: UInt64

    def __init__(
        out self,
        pre_parameter_generation_id: String,
        post_parameter_generation_id: String,
        reset_event_sha256: String,
        validated_selection_count: UInt64,
    ):
        self._pre_parameter_generation_id = pre_parameter_generation_id
        self._post_parameter_generation_id = post_parameter_generation_id
        self._reset_event_sha256 = reset_event_sha256
        self._validated_selection_count = validated_selection_count

    def pre_parameter_generation_id(self) -> String:
        return self._pre_parameter_generation_id

    def post_parameter_generation_id(self) -> String:
        return self._post_parameter_generation_id

    def reset_event_sha256(self) -> String:
        return self._reset_event_sha256

    def validated_selection_count(self) -> UInt64:
        return self._validated_selection_count
