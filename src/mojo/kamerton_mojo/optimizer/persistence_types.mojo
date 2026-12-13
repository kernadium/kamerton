"""Privately owned values for authenticated optimizer-state persistence."""

from std.collections import List

from kamerton_mojo.configuration import OptimizerVariant
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _OptimizerStateCompatibility,
)
from kamerton_mojo.optimizer.state import (
    OptimizerMomentKind,
    OptimizerMomentStorageKind,
    OptimizerState,
)


# contract: OPT-STATE-001 exact maximal eight-field descriptor.
comptime _MAXIMUM_DESCRIPTOR_BYTE_COUNT = UInt64(1404)
comptime _MAXIMUM_MEMBER_BYTE_COUNT = UInt64(16 * 1024 * 1024)


struct OptimizerStateArtifactPayloads(Movable):
    """Defensively capture the three nonempty whole-byte artifact members."""

    var _descriptor_bytes: List[UInt8]
    var _state_tensorpack_bytes: List[UInt8]
    var _neuron_reset_generation_ledger_bytes: List[UInt8]

    def __init__(
        out self,
        descriptor_bytes: List[UInt8],
        state_tensorpack_bytes: List[UInt8],
        neuron_reset_generation_ledger_bytes: List[UInt8],
    ) raises OptimizerStateError:
        var descriptor_count = UInt64(len(descriptor_bytes))
        var state_count = UInt64(len(state_tensorpack_bytes))
        var ledger_count = UInt64(len(neuron_reset_generation_ledger_bytes))
        if (
            descriptor_count == 0
            or descriptor_count > _MAXIMUM_DESCRIPTOR_BYTE_COUNT
            or state_count == 0
            or ledger_count == 0
            or ledger_count > _MAXIMUM_MEMBER_BYTE_COUNT
        ):
            raise OptimizerStateError.payload_extent_out_of_bounds
        self._descriptor_bytes = descriptor_bytes.copy()
        self._state_tensorpack_bytes = state_tensorpack_bytes.copy()
        self._neuron_reset_generation_ledger_bytes = (
            neuron_reset_generation_ledger_bytes.copy()
        )

    def descriptor_bytes(self) -> List[UInt8]:
        return self._descriptor_bytes.copy()

    def state_tensorpack_bytes(self) -> List[UInt8]:
        return self._state_tensorpack_bytes.copy()

    def neuron_reset_generation_ledger_bytes(self) -> List[UInt8]:
        return self._neuron_reset_generation_ledger_bytes.copy()


@fieldwise_init
struct NeuronResetGenerationEntry(ImplicitlyCopyable):
    """One positive generation for a block-intermediate coordinate."""

    var _block_number: UInt64
    var _intermediate_index: UInt64
    var _neuron_reset_generation: UInt32

    def block_number(self) -> UInt64:
        return self._block_number

    def intermediate_index(self) -> UInt64:
        return self._intermediate_index

    def neuron_reset_generation(self) -> UInt32:
        return self._neuron_reset_generation


struct NeuronResetGenerationLedger(Movable):
    """One authenticated immutable sparse neuron reset lineage."""

    var _initialization_event_identity_sha256: String
    var _entries: List[NeuronResetGenerationEntry]

    def __init__(
        out self,
        initialization_event_identity_sha256: String,
        var entries: List[NeuronResetGenerationEntry],
    ):
        self._initialization_event_identity_sha256 = (
            initialization_event_identity_sha256
        )
        self._entries = entries^

    def copy(self) raises OptimizerStateError -> Self:
        var entries = List[NeuronResetGenerationEntry](
            capacity=Int(self.entry_count())
        )
        for index in range(Int(self.entry_count())):
            entries.append(self.entry_at(UInt64(index)))
        return Self(self._initialization_event_identity_sha256, entries^)

    def initialization_event_identity_sha256(self) -> String:
        return self._initialization_event_identity_sha256

    def entry_count(self) -> UInt64:
        return UInt64(len(self._entries))

    def entry_at(
        self, index: UInt64
    ) raises OptimizerStateError -> NeuronResetGenerationEntry:
        if index >= self.entry_count():
            raise OptimizerStateError.index_out_of_range
        return self._entries[Int(index)]


struct OptimizerStateAndLedger(Movable):
    """One complete private nonaliasing state-and-ledger adoption candidate."""

    var _optimizer_state: OptimizerState
    var _neuron_reset_generation_ledger: NeuronResetGenerationLedger
    var _source_configuration_sha256: String
    var _source_compatibility: Optional[_OptimizerStateCompatibility]

    def __init__(
        out self,
        var optimizer_state: OptimizerState,
        var neuron_reset_generation_ledger: NeuronResetGenerationLedger,
    ):
        self._optimizer_state = optimizer_state^
        self._neuron_reset_generation_ledger = neuron_reset_generation_ledger^
        self._source_configuration_sha256 = ""
        self._source_compatibility = Optional[_OptimizerStateCompatibility]()

    def has_source_configuration_identity(self) -> Bool:
        return self._source_configuration_sha256 != ""

    def source_configuration_sha256(self) raises OptimizerStateError -> String:
        if not self.has_source_configuration_identity():
            raise OptimizerStateError.invalid_configuration_sha256
        return self._source_configuration_sha256

    def optimizer_variant(self) -> OptimizerVariant:
        return self._optimizer_state.optimizer_variant()

    def parameter_generation_id(self) -> String:
        return self._optimizer_state.parameter_generation_id()

    def parameter_state_count(self) -> UInt64:
        return self._optimizer_state.parameter_state_count()

    def parameter_name_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> String:
        return self._optimizer_state.parameter_name_at(parameter_index)

    def parameter_shape_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> List[UInt64]:
        return self._optimizer_state.parameter_shape_at(parameter_index)

    def moment_storage_kind_at(
        self,
        parameter_index: UInt64,
        moment_kind: OptimizerMomentKind,
    ) raises OptimizerStateError -> OptimizerMomentStorageKind:
        return self._optimizer_state.moment_storage_kind_at(
            parameter_index, moment_kind
        )

    def moment_fp32_bits_at(
        self,
        parameter_index: UInt64,
        moment_kind: OptimizerMomentKind,
    ) raises OptimizerStateError -> List[UInt32]:
        return self._optimizer_state.moment_fp32_bits_at(
            parameter_index, moment_kind
        )

    def cohort_count(self) -> UInt64:
        return self._optimizer_state.cohort_count()

    def cohort_product_bits_at(
        self, moment_kind: OptimizerMomentKind, cohort_ordinal: UInt64
    ) raises OptimizerStateError -> UInt32:
        return self._optimizer_state.cohort_product_bits_at(
            moment_kind, cohort_ordinal
        )

    def update_count(self) -> UInt64:
        return self._optimizer_state.update_count()

    def initialization_event_identity_sha256(self) -> String:
        return (
            self._neuron_reset_generation_ledger.initialization_event_identity_sha256()
        )

    def neuron_reset_generation_ledger(
        self,
    ) raises OptimizerStateError -> NeuronResetGenerationLedger:
        return self._neuron_reset_generation_ledger.copy()

    def ledger_entry_count(self) -> UInt64:
        return self._neuron_reset_generation_ledger.entry_count()

    def ledger_entry_at(
        self, index: UInt64
    ) raises OptimizerStateError -> NeuronResetGenerationEntry:
        return self._neuron_reset_generation_ledger.entry_at(index)
