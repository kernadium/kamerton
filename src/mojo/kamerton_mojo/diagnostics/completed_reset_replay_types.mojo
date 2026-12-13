"""Consumer-owned completed-reset capture and deterministic replay ports."""

from std.collections import List
from kamerton_mojo.configuration import GraphParameterRole, ParameterKind
from kamerton_mojo.configuration.aggregate_records import CohortSliceMaterials
from kamerton_mojo.diagnostics.completed_reset_types import (
    CompletedResetValidationError,
)
from kamerton_mojo.diagnostics.completed_reset_payload_types import (
    CompletedResetBinary32Payload,
    CompletedResetMomentSnapshot,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_types import (
    CompletedResetEventSliceSnapshot,
    CompletedResetStateSnapshot,
)


trait ReadOnlyCompletedResetSnapshotSource:
    """Runner-owned source that returns one admitted immutable snapshot."""

    def capture_authenticated(
        self,
    ) raises CompletedResetValidationError -> CompletedResetStateSnapshot:
        ...


struct CompletedResetMaterialReplayRequest(Movable):
    var _configuration_sha256: String
    var _current_parameter_generation_id: String
    var _parameter_seed: String
    var _initialization_identity_sha256: String
    var _selected_slices: List[CompletedResetEventSliceSnapshot]

    def __init__(
        out self,
        configuration_sha256: String,
        current_parameter_generation_id: String,
        parameter_seed: String,
        initialization_identity_sha256: String,
        selected_slices: List[CompletedResetEventSliceSnapshot],
    ):
        self._configuration_sha256 = configuration_sha256
        self._current_parameter_generation_id = current_parameter_generation_id
        self._parameter_seed = parameter_seed
        self._initialization_identity_sha256 = initialization_identity_sha256
        self._selected_slices = selected_slices.copy()

    def configuration_sha256(self) -> String:
        return self._configuration_sha256

    def current_parameter_generation_id(self) -> String:
        return self._current_parameter_generation_id

    def parameter_seed(self) -> String:
        return self._parameter_seed

    def initialization_identity_sha256(self) -> String:
        return self._initialization_identity_sha256

    def selected_slice_count(self) -> UInt64:
        return UInt64(len(self._selected_slices))

    def selected_slice_at(
        self, index: UInt64
    ) -> CompletedResetEventSliceSnapshot:
        return self._selected_slices[Int(index)]


comptime CompletedResetMaterialSlice = CohortSliceMaterials[
    CompletedResetEventSliceSnapshot,
    CompletedResetBinary32Payload,
]


trait CompletedResetMaterialReplay:
    def replay_completed_reset_material(
        self, request: CompletedResetMaterialReplayRequest
    ) raises CompletedResetValidationError -> List[CompletedResetMaterialSlice]:
        ...


@fieldwise_init
struct CompletedResetMomentKind(Equatable, ImplicitlyCopyable):
    var _code: UInt8

    comptime first = CompletedResetMomentKind(_code=0)
    comptime second = CompletedResetMomentKind(_code=1)


struct CompletedResetQ8ReplayRequest(Movable):
    """All optimizer-independent inputs for deterministic touched-block replay."""

    var _parameter_name: String
    var _dimensions: List[UInt64]
    var _parameter_kind: ParameterKind
    var _graph_role: GraphParameterRole
    var _has_block_ordinal: Bool
    var _block_ordinal: Int32
    var _moment_kind: CompletedResetMomentKind
    var _before: CompletedResetMomentSnapshot
    var _selected_elements: List[Bool]

    def __init__(
        out self,
        parameter_name: String,
        dimensions: List[UInt64],
        parameter_kind: ParameterKind,
        graph_role: GraphParameterRole,
        has_block_ordinal: Bool,
        block_ordinal: Int32,
        moment_kind: CompletedResetMomentKind,
        var before: CompletedResetMomentSnapshot,
        selected_elements: List[Bool],
    ):
        self._parameter_name = parameter_name
        self._dimensions = dimensions.copy()
        self._parameter_kind = parameter_kind
        self._graph_role = graph_role
        self._has_block_ordinal = has_block_ordinal
        self._block_ordinal = block_ordinal
        self._moment_kind = moment_kind
        self._before = before^
        self._selected_elements = selected_elements.copy()

    def parameter_name(self) -> String:
        return self._parameter_name

    def dimensions(self) -> List[UInt64]:
        return self._dimensions.copy()

    def parameter_kind(self) -> ParameterKind:
        return self._parameter_kind

    def graph_role(self) -> GraphParameterRole:
        return self._graph_role

    def has_block_ordinal(self) -> Bool:
        return self._has_block_ordinal

    def block_ordinal(self) -> Int32:
        return self._block_ordinal

    def moment_kind(self) -> CompletedResetMomentKind:
        return self._moment_kind

    def before(self) -> CompletedResetMomentSnapshot:
        return self._before.copy()

    def selected_elements(self) -> List[Bool]:
        return self._selected_elements.copy()


trait CompletedResetQ8Replay:
    def replay_completed_reset_q8(
        self, request: CompletedResetQ8ReplayRequest
    ) raises CompletedResetValidationError -> CompletedResetMomentSnapshot:
        ...
