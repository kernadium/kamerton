"""Stable typed refusals at the runner request boundary."""


@fieldwise_init
struct RunnerRequestError(Equatable, ImplicitlyCopyable):
    """One closed parse failure class with its protocol exit mapping."""

    var _variant: UInt8

    comptime format = RunnerRequestError(_variant=1)
    comptime schema = RunnerRequestError(_variant=2)

    def identifier(self) -> String:
        """Return the stable refusal identity."""
        if self == Self.format:
            return "io_or_format_error"
        if self == Self.schema:
            return "usage_or_configuration_error"
        return "unknown_runner_request_error"

    def exit_code(self) -> Int32:
        """Return the exact PROTOCOL-001 process exit class."""
        if self == Self.format:
            return 4
        if self == Self.schema:
            return 2
        return 1


@fieldwise_init
struct RunnerDispatchError(Equatable, ImplicitlyCopyable):
    """One closed semantic, authentication, or result-boundary failure."""

    var _variant: UInt8

    comptime invalid_request = RunnerDispatchError(_variant=1)
    comptime input_digest_mismatch = RunnerDispatchError(_variant=2)
    comptime invalid_result = RunnerDispatchError(_variant=3)
    comptime output_set_mismatch = RunnerDispatchError(_variant=4)
    comptime executor_contract_violation = RunnerDispatchError(_variant=5)

    def identifier(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.invalid_request:
            return "invalid_request"
        if self == Self.input_digest_mismatch:
            return "input_digest_mismatch"
        if self == Self.invalid_result:
            return "invalid_result"
        if self == Self.output_set_mismatch:
            return "output_set_mismatch"
        if self == Self.executor_contract_violation:
            return "executor_contract_violation"
        return "unknown_runner_dispatch_error"

    def exit_code(self) -> Int32:
        """Map admission/authentication failures into PROTOCOL-001 classes."""
        if self == Self.invalid_request:
            return 2
        if self == Self.input_digest_mismatch:
            return 4
        return 1


@fieldwise_init
struct ArtifactPublicationError(Equatable, ImplicitlyCopyable):
    """One closed report-last publication failure class."""

    var _variant: UInt8

    comptime path_escape = ArtifactPublicationError(_variant=1)
    comptime output_already_exists = ArtifactPublicationError(_variant=2)
    comptime output_commit_failed = ArtifactPublicationError(_variant=3)
    comptime output_cleanup_failed = ArtifactPublicationError(_variant=4)
    comptime output_set_mismatch = ArtifactPublicationError(_variant=5)
    comptime writer_contract_violation = ArtifactPublicationError(_variant=6)

    def identifier(self) -> String:
        """Return the stable refusal identity."""
        if self == Self.path_escape:
            return "path_escape"
        if self == Self.output_already_exists:
            return "output_already_exists"
        if self == Self.output_commit_failed:
            return "output_commit_failed"
        if self == Self.output_cleanup_failed:
            return "output_cleanup_failed"
        if self == Self.output_set_mismatch:
            return "output_set_mismatch"
        if self == Self.writer_contract_violation:
            return "writer_contract_violation"
        return "unknown_artifact_publication_error"

    def exit_code(self) -> Int32:
        """Map every publication failure to PROTOCOL-001 I/O-or-format."""
        return 4


@fieldwise_init
struct OrderedBatchError(Equatable, ImplicitlyCopyable):
    """One closed ordered-batch admission or adapter-contract failure."""

    var _variant: UInt8

    comptime noncanonical_item_id = OrderedBatchError(_variant=1)
    comptime empty_batch = OrderedBatchError(_variant=2)
    comptime item_limit_exceeded = OrderedBatchError(_variant=3)
    comptime duplicate_item_id = OrderedBatchError(_variant=4)
    comptime item_identity_changed = OrderedBatchError(_variant=5)
    comptime invalid_single_request_result = OrderedBatchError(_variant=6)
    comptime invalid_disposition = OrderedBatchError(_variant=7)
    comptime executor_contract_violation = OrderedBatchError(_variant=8)

    def identifier(self) -> String:
        """Return the stable failure identity."""
        if self == Self.noncanonical_item_id:
            return "noncanonical_item_id"
        if self == Self.empty_batch:
            return "empty_batch"
        if self == Self.item_limit_exceeded:
            return "item_limit_exceeded"
        if self == Self.duplicate_item_id:
            return "duplicate_item_id"
        if self == Self.item_identity_changed:
            return "item_identity_changed"
        if self == Self.invalid_single_request_result:
            return "invalid_single_request_result"
        if self == Self.invalid_disposition:
            return "invalid_disposition"
        if self == Self.executor_contract_violation:
            return "executor_contract_violation"
        return "unknown_ordered_batch_error"
