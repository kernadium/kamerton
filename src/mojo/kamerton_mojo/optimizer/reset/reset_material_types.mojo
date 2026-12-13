"""Consumer-owned optimizer reset material request/result and provider values."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration.aggregate_records import (
    CohortSliceMaterials,
    CohortSlicePayload,
)
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetSelection,
    OptimizerResetTensorAxis,
)


struct OptimizerResetTensorMaterial(CohortSlicePayload):
    """One owned little-endian fp32 reset slice from a material provider."""

    var _parameter_name: String
    var _axis: OptimizerResetTensorAxis
    var _fixed_index: UInt64
    var _extent: UInt64
    var _payload: List[UInt8]
    var _payload_sha256: String

    def __init__(
        out self,
        parameter_name: String,
        axis: OptimizerResetTensorAxis,
        fixed_index: UInt64,
        extent: UInt64,
        payload: List[UInt8],
        payload_sha256: String,
    ):
        self._parameter_name = parameter_name
        self._axis = axis
        self._fixed_index = fixed_index
        self._extent = extent
        self._payload = payload.copy()
        self._payload_sha256 = payload_sha256

    def copy(self) -> Self:
        return Self(
            self._parameter_name,
            self._axis,
            self._fixed_index,
            self._extent,
            self._payload,
            self._payload_sha256,
        )

    def parameter_name(self) -> String:
        return self._parameter_name

    def axis(self) -> OptimizerResetTensorAxis:
        return self._axis

    def fixed_index(self) -> UInt64:
        return self._fixed_index

    def extent(self) -> UInt64:
        return self._extent

    def payload(self) -> List[UInt8]:
        return self._payload.copy()

    def payload_sha256(self) -> String:
        return self._payload_sha256


comptime OptimizerResetSliceMaterial = CohortSliceMaterials[
    OptimizerResetSelection,
    OptimizerResetTensorMaterial,
]


struct OptimizerResetMaterialRequest(Movable):
    """Exact optimizer-derived request handed to the reset-material provider."""

    var _configuration_identity: String
    var _configuration_sha256: String
    var _current_parameter_generation_id: String
    var _parameter_seed_identity: String
    var _initialization_lineage_identity_sha256: String
    var _selections: List[OptimizerResetSelection]
    var _prng_semantics_id: String
    var _record_versions: RecordConsumedVersions

    def __init__(
        out self,
        configuration_identity: String,
        configuration_sha256: String,
        current_parameter_generation_id: String,
        parameter_seed_identity: String,
        initialization_lineage_identity_sha256: String,
        selections: List[OptimizerResetSelection],
        prng_semantics_id: String,
        record_versions: RecordConsumedVersions,
    ):
        self._configuration_identity = configuration_identity
        self._configuration_sha256 = configuration_sha256
        self._current_parameter_generation_id = current_parameter_generation_id
        self._parameter_seed_identity = parameter_seed_identity
        self._initialization_lineage_identity_sha256 = (
            initialization_lineage_identity_sha256
        )
        self._selections = selections.copy()
        self._prng_semantics_id = prng_semantics_id
        self._record_versions = record_versions

    def copy(self) -> Self:
        return Self(
            self._configuration_identity,
            self._configuration_sha256,
            self._current_parameter_generation_id,
            self._parameter_seed_identity,
            self._initialization_lineage_identity_sha256,
            self._selections,
            self._prng_semantics_id,
            self._record_versions,
        )

    def configuration_identity(self) -> String:
        return self._configuration_identity

    def configuration_sha256(self) -> String:
        return self._configuration_sha256

    def current_parameter_generation_id(self) -> String:
        return self._current_parameter_generation_id

    def parameter_seed_identity(self) -> String:
        return self._parameter_seed_identity

    def initialization_lineage_identity_sha256(self) -> String:
        return self._initialization_lineage_identity_sha256

    def selection_count(self) -> UInt64:
        return UInt64(len(self._selections))

    def selection_at(
        self, index: UInt64
    ) raises OptimizerStateError -> OptimizerResetSelection:
        if index >= self.selection_count():
            raise OptimizerStateError.index_out_of_range
        return self._selections[Int(index)]

    def prng_semantics_id(self) -> String:
        return self._prng_semantics_id

    def record_versions(self) -> RecordConsumedVersions:
        return self._record_versions

    def matches(self, other: Self) raises OptimizerStateError -> Bool:
        if (
            self._configuration_identity != other._configuration_identity
            or self._configuration_sha256 != other._configuration_sha256
            or self._current_parameter_generation_id
            != other._current_parameter_generation_id
            or self._parameter_seed_identity != other._parameter_seed_identity
            or self._initialization_lineage_identity_sha256
            != other._initialization_lineage_identity_sha256
            or self._prng_semantics_id != other._prng_semantics_id
            or not self._record_versions.same(other._record_versions)
            or self.selection_count() != other.selection_count()
        ):
            return False
        for index in range(Int(self.selection_count())):
            if self._selections[index] != other._selections[index]:
                return False
        return True


struct OptimizerResetMaterialResult(Movable):
    """One complete provider response with an exact echoed request."""

    var _request: OptimizerResetMaterialRequest
    var _provider_identity: String
    var _seed_identity: String
    var _route_identity: String
    var _initialization_lineage_identity_sha256: String
    var _slices: List[OptimizerResetSliceMaterial]

    def __init__(
        out self,
        var request: OptimizerResetMaterialRequest,
        provider_identity: String,
        seed_identity: String,
        route_identity: String,
        initialization_lineage_identity_sha256: String,
        var slices: List[OptimizerResetSliceMaterial],
    ):
        self._request = request^
        self._provider_identity = provider_identity
        self._seed_identity = seed_identity
        self._route_identity = route_identity
        self._initialization_lineage_identity_sha256 = (
            initialization_lineage_identity_sha256
        )
        self._slices = slices^

    def request_matches(
        self, request: OptimizerResetMaterialRequest
    ) raises OptimizerStateError -> Bool:
        return self._request.matches(request)

    def copy(self) -> Self:
        var slices = List[OptimizerResetSliceMaterial](
            capacity=len(self._slices)
        )
        for index in range(len(self._slices)):
            slices.append(self._slices[index].copy())
        return Self(
            self._request.copy(),
            self._provider_identity,
            self._seed_identity,
            self._route_identity,
            self._initialization_lineage_identity_sha256,
            slices^,
        )

    def provider_identity(self) -> String:
        return self._provider_identity

    def seed_identity(self) -> String:
        return self._seed_identity

    def route_identity(self) -> String:
        return self._route_identity

    def initialization_lineage_identity_sha256(self) -> String:
        return self._initialization_lineage_identity_sha256

    def slice_count(self) -> UInt64:
        return UInt64(len(self._slices))

    def slice_at(
        self, index: UInt64
    ) raises OptimizerStateError -> OptimizerResetSliceMaterial:
        if index >= self.slice_count():
            raise OptimizerStateError.index_out_of_range
        return self._slices[Int(index)].copy()


trait OptimizerResetMaterialProvider:
    """Consumer-owned provider of exact ephemeral reset-weight slices."""

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) raises OptimizerStateError -> OptimizerResetMaterialResult:
        ...
