"""Owned backend-free DTOs for one parsed engine request."""

from std.collections import List
from kamerton_mojo.configuration import ExecutionRoute


@fieldwise_init
struct RunnerJsonTokenKind(Equatable, ImplicitlyCopyable):
    """Closed token kinds for an already validated arbitrary JSON value."""

    var _variant: UInt8

    comptime object_start = RunnerJsonTokenKind(_variant=1)
    comptime object_end = RunnerJsonTokenKind(_variant=2)
    comptime array_start = RunnerJsonTokenKind(_variant=3)
    comptime array_end = RunnerJsonTokenKind(_variant=4)
    comptime member_name = RunnerJsonTokenKind(_variant=5)
    comptime string = RunnerJsonTokenKind(_variant=6)
    comptime number = RunnerJsonTokenKind(_variant=7)
    comptime boolean_true = RunnerJsonTokenKind(_variant=8)
    comptime boolean_false = RunnerJsonTokenKind(_variant=9)
    comptime null = RunnerJsonTokenKind(_variant=10)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        return self._identifier_group_one()

    def _identifier_group_zero(self) -> String:
        if self == Self.object_start:
            return "object_start"
        if self == Self.object_end:
            return "object_end"
        if self == Self.array_start:
            return "array_start"
        if self == Self.array_end:
            return "array_end"
        if self == Self.member_name:
            return "member_name"
        if self == Self.string:
            return "string"
        if self == Self.number:
            return "number"
        return "unknown_json_token"

    def _identifier_group_one(self) -> String:
        if self == Self.boolean_true:
            return "boolean_true"
        if self == Self.boolean_false:
            return "boolean_false"
        if self == Self.null:
            return "null"
        return "unknown_json_token"


@fieldwise_init
struct RunnerJsonToken(ImplicitlyCopyable):
    """One token from the parsed-once configuration JSON value."""

    var _kind: RunnerJsonTokenKind
    var _text: String

    def kind(self) -> RunnerJsonTokenKind:
        return self._kind

    def text(self) -> String:
        """Return decoded string text or the exact finite number lexeme."""
        return self._text


struct RunnerJsonValue(Movable):
    """One complete parsed JSON value represented as an owned token tape."""

    var _tokens: List[RunnerJsonToken]

    def __init__(out self, var tokens: List[RunnerJsonToken]):
        self._tokens = tokens^

    def copy(self) -> Self:
        return Self(self._tokens.copy())

    def token_count(self) -> UInt64:
        return UInt64(len(self._tokens))

    def tokens(self) -> List[RunnerJsonToken]:
        return self._tokens.copy()


@fieldwise_init
struct RequestedExecution(ImplicitlyCopyable):
    """Unresolved requested execution identity retained for dispatch."""

    var _route: ExecutionRoute
    var _master_dtype: String
    var _compute_dtype: String
    var _accumulation_dtype: String
    var _storage_dtype: String
    var _materialization_permission: String

    def route(self) -> ExecutionRoute:
        return self._route

    def master_dtype(self) -> String:
        return self._master_dtype

    def compute_dtype(self) -> String:
        return self._compute_dtype

    def accumulation_dtype(self) -> String:
        return self._accumulation_dtype

    def storage_dtype(self) -> String:
        return self._storage_dtype

    def materialization_permission(self) -> String:
        return self._materialization_permission


@fieldwise_init
struct ArtifactReference(ImplicitlyCopyable):
    """One parsed input declaration awaiting semantic authentication."""

    var _name: String
    var _contract_id: String
    var _media_type: String
    var _path: String
    var _byte_count: String
    var _sha256: String

    def name(self) -> String:
        return self._name

    def contract_id(self) -> String:
        return self._contract_id

    def media_type(self) -> String:
        return self._media_type

    def path(self) -> String:
        return self._path

    def byte_count(self) -> String:
        return self._byte_count

    def sha256(self) -> String:
        return self._sha256


@fieldwise_init
struct OutputDeclaration(ImplicitlyCopyable):
    """One parsed expected-output declaration awaiting dispatch checks."""

    var _name: String
    var _contract_id: String
    var _media_type: String
    var _path: String

    def name(self) -> String:
        return self._name

    def contract_id(self) -> String:
        return self._contract_id

    def media_type(self) -> String:
        return self._media_type

    def path(self) -> String:
        return self._path


@fieldwise_init
struct EngineRequest(Movable):
    """One immutable closed executable-protocol request envelope."""

    var _contract_id: String
    var _request_id: String
    var _verb: String
    var _output_directory: String
    var _requested_execution: RequestedExecution
    var _allow_substitution: Bool
    var _configuration: RunnerJsonValue
    var _inputs: List[ArtifactReference]
    var _expected_outputs: List[OutputDeclaration]
    var _source_bytes: List[UInt8]

    def copy(self) -> Self:
        """Return a fresh request snapshot without sharing owned collections."""
        return Self(
            self._contract_id,
            self._request_id,
            self._verb,
            self._output_directory,
            self._requested_execution,
            self._allow_substitution,
            self._configuration.copy(),
            self._inputs.copy(),
            self._expected_outputs.copy(),
            self._source_bytes.copy(),
        )

    def contract_id(self) -> String:
        return self._contract_id

    def request_id(self) -> String:
        return self._request_id

    def verb(self) -> String:
        return self._verb

    def output_directory(self) -> String:
        return self._output_directory

    def requested_execution(self) -> RequestedExecution:
        return self._requested_execution

    def allow_substitution(self) -> Bool:
        return self._allow_substitution

    def configuration(self) -> RunnerJsonValue:
        return self._configuration.copy()

    def inputs(self) -> List[ArtifactReference]:
        return self._inputs.copy()

    def expected_outputs(self) -> List[OutputDeclaration]:
        return self._expected_outputs.copy()

    def _source_snapshot(self) -> List[UInt8]:
        """Return the parser-owned bytes used to reauthenticate dispatch."""
        return self._source_bytes.copy()
