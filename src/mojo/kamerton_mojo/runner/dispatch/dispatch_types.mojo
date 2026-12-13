"""Owned values and consumer ports for one semantic runner dispatch."""

from std.collections import List

from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RequestedExecution,
    RunnerJsonValue,
)


@fieldwise_init
struct DispatchRoute(Equatable, ImplicitlyCopyable):
    """Closed current PROTOCOL-001 ordinary route."""

    var _variant: UInt8

    comptime capabilities = DispatchRoute(_variant=1)
    comptime initialize = DispatchRoute(_variant=2)
    comptime forward = DispatchRoute(_variant=3)
    comptime backward = DispatchRoute(_variant=4)
    comptime backward_from_cache = DispatchRoute(_variant=5)
    comptime apply_optimizer = DispatchRoute(_variant=6)
    comptime train_step = DispatchRoute(_variant=7)
    comptime train = DispatchRoute(_variant=8)
    comptime inspect = DispatchRoute(_variant=10)
    comptime reset_neurons = DispatchRoute(_variant=11)
    comptime dump_activations = DispatchRoute(_variant=13)
    comptime selftest = DispatchRoute(_variant=15)

    def _verb_group_one(self) -> String:
        if self == Self.capabilities:
            return "capabilities"
        if self == Self.initialize:
            return "init"
        if self == Self.forward:
            return "forward"
        if self == Self.backward:
            return "backward"
        if self == Self.backward_from_cache:
            return "backward-from-cache"
        return ""

    def _verb_group_two(self) -> String:
        if self == Self.apply_optimizer:
            return "apply-optimizer"
        if self == Self.train_step:
            return "train-step"
        if self == Self.train:
            return "train"
        if self == Self.inspect:
            return "inspect"
        return ""

    def _verb_group_three(self) -> String:
        if self == Self.reset_neurons:
            return "reset-neurons"
        if self == Self.dump_activations:
            return "dump-activations"
        if self == Self.selftest:
            return "selftest"
        return ""

    def verb(self) -> String:
        var verb = self._verb_group_one()
        if verb == "":
            verb = self._verb_group_two()
        if verb == "":
            verb = self._verb_group_three()
        if verb != "":
            return verb^
        return "unknown-runner-route"


struct RunnerInputPayload(Movable):
    """Caller-owned exact bytes paired with one declared input identity."""

    var _reference: ArtifactReference
    var _bytes: List[UInt8]

    def __init__(
        out self, reference: ArtifactReference, var bytes: List[UInt8]
    ):
        self._reference = reference
        self._bytes = bytes^

    def reference(self) -> ArtifactReference:
        return self._reference

    def name(self) -> String:
        """The declared role name, without copying the rest of the reference."""
        return self._reference._name

    def has_name(self, role: String) -> Bool:
        """Whether the declared role name is `role`, compared in place."""
        return self._reference._name == role

    def copy(self) -> Self:
        return Self(self._reference, self._bytes.copy())

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()


struct RunnerOutputPayload(Movable):
    """Engine-produced exact bytes paired with one declared output identity."""

    var _declaration: OutputDeclaration
    var _bytes: List[UInt8]

    def __init__(
        out self, declaration: OutputDeclaration, var bytes: List[UInt8]
    ):
        self._declaration = declaration
        self._bytes = bytes^

    def declaration(self) -> OutputDeclaration:
        return self._declaration

    def copy(self) -> Self:
        return Self(self._declaration, self._bytes.copy())

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()


@fieldwise_init
struct _RunnerExecutionAdmission(Equatable, ImplicitlyCopyable):
    var _variant: UInt8


comptime _RUNNER_EXECUTION_ADMISSION = _RunnerExecutionAdmission(_variant=0xD1)


struct RunnerExecutionResult(Movable):
    """Typed engine result awaiting generic report-envelope authentication."""

    var _exit_code: Int32
    var _resolved_execution: RequestedExecution
    var _outputs: List[RunnerOutputPayload]
    var _report_bytes: List[UInt8]

    def __init__(
        out self,
        exit_code: Int32,
        resolved_execution: RequestedExecution,
        var outputs: List[RunnerOutputPayload],
        var report_bytes: List[UInt8],
        admission: _RunnerExecutionAdmission,
    ) raises RunnerDispatchError:
        if (
            admission != _RUNNER_EXECUTION_ADMISSION
            or exit_code < 0
            or exit_code > 5
            or len(report_bytes) == 0
            or exit_code != 0
            and len(outputs) != 0
        ):
            raise RunnerDispatchError.invalid_result
        self._exit_code = exit_code
        self._resolved_execution = resolved_execution
        self._outputs = outputs^
        self._report_bytes = report_bytes^

    def exit_code(self) -> Int32:
        return self._exit_code

    def resolved_execution(self) -> RequestedExecution:
        return self._resolved_execution

    def output_count(self) -> UInt64:
        return UInt64(len(self._outputs))

    def output_at(
        self, index: UInt64
    ) raises RunnerDispatchError -> RunnerOutputPayload:
        if index >= self.output_count():
            raise RunnerDispatchError.invalid_result
        return self._outputs[Int(index)].copy()

    def report_bytes(self) -> List[UInt8]:
        return self._report_bytes.copy()


def _admit_runner_execution_result(
    exit_code: Int32,
    resolved_execution: RequestedExecution,
    var outputs: List[RunnerOutputPayload],
    var report_bytes: List[UInt8],
) raises RunnerDispatchError -> RunnerExecutionResult:
    """Admit a verb-specific result after its engine adapter validates it."""
    return RunnerExecutionResult(
        exit_code,
        resolved_execution,
        outputs^,
        report_bytes^,
        _RUNNER_EXECUTION_ADMISSION,
    )


struct RunnerDispatchRequest(Movable):
    """One parsed request, exact inputs, and report destination."""

    var _request: EngineRequest
    var _inputs: List[RunnerInputPayload]
    var _report_destination: String

    def __init__(
        out self,
        var request: EngineRequest,
        var inputs: List[RunnerInputPayload],
        report_destination: String,
    ):
        self._request = request^
        self._inputs = inputs^
        self._report_destination = report_destination

    def request(self) -> EngineRequest:
        return self._request.copy()

    def inputs(self) -> List[RunnerInputPayload]:
        var result = List[RunnerInputPayload](capacity=len(self._inputs))
        for index in range(len(self._inputs)):
            result.append(self._inputs[index].copy())
        return result^

    def report_destination(self) -> String:
        return self._report_destination


trait RunnerDispatchExecutor:
    """Consumer-owned exact verb adapter; it owns no publication."""

    def execute(
        mut self,
        route: DispatchRoute,
        request: EngineRequest,
        request_sha256: String,
        inputs: List[RunnerInputPayload],
    ) raises RunnerDispatchError -> RunnerExecutionResult:
        """Validate verb-specific semantics, resolve, and execute once."""
        ...


trait RunnerCapabilityAuthority:
    """Consumer-owned binding to the selected route's capability registry."""

    def authenticate_capabilities(
        self,
        requested_execution: RequestedExecution,
        capability_evidence: ArtifactReference,
        capabilities: RunnerJsonValue,
    ) raises RunnerDispatchError:
        """Authenticate one complete capabilities result and retained evidence."""
        ...

    def authenticate_refusal(
        self,
        requested_execution: RequestedExecution,
        reason_code: String,
        capability_predicate_id: String,
        predicate_value: Bool,
    ) raises RunnerDispatchError:
        """Authenticate one route-bound registered false predicate."""
        ...
