"""Exact private graph outputs and operation-owned inline provenance before publication."""

from std.collections import List

from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.types import RunnerJsonValue


struct PreparedGraphArtifacts(Movable):
    var _outputs: List[RunnerOutputPayload]
    var _provenance: Optional[RunnerJsonValue]

    def __init__(
        out self,
        var outputs: List[RunnerOutputPayload],
        var provenance: Optional[RunnerJsonValue],
    ):
        self._outputs = outputs^
        self._provenance = provenance^

    def outputs(self) -> List[RunnerOutputPayload]:
        var outputs = List[RunnerOutputPayload]()
        for index in range(len(self._outputs)):
            outputs.append(self._outputs[index].copy())
        return outputs^

    def provenance(self) -> Optional[RunnerJsonValue]:
        if self._provenance:
            return Optional[RunnerJsonValue](self._provenance.value().copy())
        return Optional[RunnerJsonValue]()
