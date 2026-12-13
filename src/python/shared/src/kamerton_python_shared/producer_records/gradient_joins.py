"""Checking-only retained gradient report joins; byte and live-state admission stay native."""

import re
import struct
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol, cast

import rfc8785
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.producer_records.reader import ProducerRecordReader
from kamerton_python_shared.runner.record_projection import content_identity

_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_COUNT = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)
_FP32_EXPONENT = 0x7F80_0000  # Contract: IEEE binary32 nonfinite exponent field.


class GradientPayloadRecord(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def payload(self) -> bytes: ...


@dataclass(frozen=True, slots=True)
class GradientAuthorityFields[Parameters, Record]:
    """Private captured metadata; never a sealed native registry or admission receipt."""

    parameters: Parameters
    records: tuple[Record, ...]
    batch_identity: str


def require_gradient_record_inventory[Record: GradientPayloadRecord, DType](
    records: tuple[Record, ...],
    parameter_plan: Iterable[ParameterDescriptor],
    dtypes: tuple[Callable[[Record], DType], DType],
    refusals: tuple[Callable[[str], Exception], Callable[[str], Exception]],
) -> None:
    """Check actual retained bytes against the declared plan; never form engine gradients."""

    read_dtype, binary32_dtype = dtypes
    invalid, nonfinite = refusals
    plan = sorted(parameter_plan, key=lambda item: item.name.canonical_name.encode())
    if len(records) != len(plan):
        raise invalid("gradient snapshot must contain the complete parameter inventory")
    for item, expected in zip(records, plan, strict=True):
        if (item.name, item.shape, read_dtype(item)) != (
            expected.name.canonical_name,
            expected.shape.dimensions,
            binary32_dtype,
        ):
            raise invalid("gradient name, shape or dtype differs from its parameter")
        if any(
            bits & _FP32_EXPONENT == _FP32_EXPONENT
            for (bits,) in struct.iter_unpack("<I", item.payload)
        ):
            raise nonfinite("gradient contains NaN or infinity")


@dataclass(frozen=True, slots=True)
class GradientReportInputs:
    snapshot: dict[str, Any]
    current: dict[str, RequestArtifactReference]
    source: RequestArtifactReference
    target: RequestArtifactReference
    generation: str


@dataclass(frozen=True, slots=True)
class GradientCaptureReaders[Parameters, Records]:
    """Native metadata projections and byte readers; no engine execution or upload port."""

    adopt_generation: Callable[[Parameters, str], Parameters]
    phase_snapshot: Callable[
        [
            tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
            Parameters,
            tuple[RequestArtifactReference, bytes],
        ],
        dict[str, object],
    ]
    gradient_records: Callable[[RequestArtifactReference, bytes], Records]
    source_transaction: Callable[[RequestArtifactReference, RequestArtifactReference], str]
    resolved_execution: Callable[[ParsedRequest], RequestedExecution]

    @classmethod
    def for_configuration[Configuration, Facts](
        cls,
        configuration: Configuration,
        facts: Facts,
        projections: tuple[
            Callable[
                [
                    tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
                    Configuration,
                    Facts,
                    Parameters,
                    tuple[RequestArtifactReference, bytes],
                ],
                dict[str, object],
            ],
            Callable[[Configuration, RequestArtifactReference, bytes], Records],
        ],
        identities: tuple[
            Callable[[RequestArtifactReference, RequestArtifactReference], str],
            Callable[[ParsedRequest], RequestedExecution],
            Callable[[Parameters, str], Parameters],
        ],
    ) -> GradientCaptureReaders[Parameters, Records]:
        """Bind authenticated configuration/facts once, without computing a gradient."""

        phase_snapshot, gradient_records = projections
        source_transaction, resolved_execution, adopt_generation = identities
        return cls(
            adopt_generation,
            lambda phase, adopted, gradient: phase_snapshot(
                phase, configuration, facts, adopted, gradient
            ),
            lambda reference, payload: gradient_records(configuration, reference, payload),
            source_transaction,
            resolved_execution,
        )


@dataclass(frozen=True, slots=True)
class GradientAuthorityAdapter[
    Configuration,
    Parameters,
    Facts,
    Record: GradientPayloadRecord,
    DType,
]:
    """Bind native gradient record, phase, and generation readers into one authenticator."""

    reader: GradientReportReader
    read_records: Callable[[Configuration, RequestArtifactReference, bytes], tuple[Record, ...]]
    parameter_plan: Callable[[Configuration], Iterable[ParameterDescriptor]]
    dtypes: tuple[Callable[[Record], DType], DType]
    refusals: tuple[Callable[[str], Exception], Callable[[str], Exception]]
    phase_snapshot: Callable[
        [
            tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
            Configuration,
            Facts,
            Parameters,
            tuple[RequestArtifactReference, bytes],
        ],
        dict[str, object],
    ]
    identities: tuple[
        Callable[[RequestArtifactReference, RequestArtifactReference], str],
        Callable[[ParsedRequest], RequestedExecution],
        Callable[[Parameters, str], Parameters],
    ]

    def records(
        self, configuration: Configuration, reference: RequestArtifactReference, payload: bytes
    ) -> tuple[Record, ...]:
        items = self.read_records(configuration, reference, payload)
        require_gradient_record_inventory(
            items, self.parameter_plan(configuration), self.dtypes, self.refusals
        )
        return items

    def __call__(
        self,
        request: ParsedRequest,
        configuration: Configuration,
        parameters: Parameters,
        facts: Facts,
        payloads: Mapping[str, bytes],
    ) -> GradientAuthorityFields[Parameters, Record]:
        return self.reader.authenticated_authority(
            request,
            parameters,
            payloads,
            GradientCaptureReaders.for_configuration(
                configuration, facts, (self.phase_snapshot, self.records), self.identities
            ),
        )


class GradientReportReader:
    """One readonly report parser, bound to the existing native typed refusal adapter."""

    def __init__(self, records: ProducerRecordReader, tensorpack_format: tuple[str, str]) -> None:
        self._records = records
        self._tensorpack_format = tensorpack_format

    def authenticated_authority[Parameters, Record](
        self,
        request: ParsedRequest,
        parameters: Parameters,
        payloads: Mapping[str, bytes],
        readers: GradientCaptureReaders[Parameters, tuple[Record, ...]],
    ) -> GradientAuthorityFields[Parameters, Record]:
        """Retain the captured DTO fields; this does not construct a sealed engine registry."""

        return GradientAuthorityFields(
            *self.authenticated_capture(request, parameters, payloads, readers)
        )

    def authenticated_capture[Parameters, Records](
        self,
        request: ParsedRequest,
        parameters: Parameters,
        payloads: Mapping[str, bytes],
        readers: GradientCaptureReaders[Parameters, Records],
    ) -> tuple[Parameters, Records, str]:
        """Join actual captured bytes before native authority construction and device upload."""

        report = self._records.producer_document(payloads["gradient_snapshot_report"])
        report_inputs = self.inputs(request, report)
        current = report_inputs.current
        source, target = report_inputs.source, report_inputs.target
        adopted = readers.adopt_generation(parameters, report_inputs.generation)
        expected = readers.phase_snapshot(
            (request, report["verb"], (current["parameters"], source, target)),
            adopted,
            (current["gradient_snapshot"], payloads["gradient_snapshot"]),
        )
        self.require_snapshot_match(
            report_inputs.snapshot,
            expected,
            report,
            (request.requested_execution, readers.resolved_execution(request)),
        )
        return (
            adopted,
            readers.gradient_records(current["gradient_snapshot"], payloads["gradient_snapshot"]),
            readers.source_transaction(source, target),
        )

    def source_identity(self, value: object, role: str) -> RequestArtifactReference:
        names = {"name", "contract_id", "media_type", "byte_count", "sha256"}
        if (
            type(value) is not dict
            or set(value) != names
            or any(type(item) is not str for item in value.values())
        ):
            raise self._records.refusal(
                "io_or_format_error", 4, "gradient source identity is malformed"
            )
        item = RequestArtifactReference(path="", **value)
        if (
            item.name != role
            or item.contract_id != self._tensorpack_format[0]
            or item.media_type != self._tensorpack_format[1]
        ):
            raise self._records.refusal(
                "usage_or_configuration_error", 2, "gradient source identity differs from its role"
            )
        if (
            not _DIGEST.fullmatch(item.sha256)
            or not _COUNT.fullmatch(item.byte_count)
            or item.byte_count == "0"
        ):
            raise self._records.refusal(
                "io_or_format_error", 4, "gradient source digest/count is malformed"
            )
        return item

    def inputs(self, request: ParsedRequest, report: dict[str, Any]) -> GradientReportInputs:
        snapshots = self._records.producer_snapshots(report)
        inputs = self._records.gradient_producer_inputs(request, report)
        current = {item.name: item for item in request.inputs}
        if len(snapshots) != 1:
            raise self._records.refusal(
                "io_or_format_error", 4, "gradient report must carry one snapshot"
            )
        snapshot = snapshots[0]
        identities = snapshot["input_artifact_identities"]
        if len(identities) != 1:
            raise self._records.refusal(
                "io_or_format_error", 4, "gradient input identity is malformed"
            )
        source = self.source_identity(identities[0], "input")
        target = self.source_identity(snapshot.get("target_artifact_identity"), "target")
        for item in (source, target):
            if item.name in inputs and content_identity(inputs[item.name]) != content_identity(
                item
            ):
                raise self._records.refusal(
                    "usage_or_configuration_error",
                    2,
                    "gradient source identity differs from producer input",
                )
        generation = self._records.require_digest(snapshot.get("parameter_generation_id"))
        for name in (
            "configuration_sha256",
            "parameter_inventory_sha256",
            "parameter_fingerprint_sha256",
        ):
            self._records.require_digest(snapshot.get(name))
        self._records.require_gradient_provenance(report, generation)
        return GradientReportInputs(snapshot, current, source, target, generation)

    def require_snapshot_match(
        self,
        snapshot: dict[str, Any],
        expected: dict[str, object],
        report: dict[str, Any],
        executions: tuple[RequestedExecution, RequestedExecution],
    ) -> None:
        requested, resolved = executions
        execution = {
            "requested_execution": asdict(requested),
            "resolved_execution": asdict(resolved),
        }
        if rfc8785.dumps(snapshot) != rfc8785.dumps(cast(Any, expected)) or any(
            report[name] != value for name, value in execution.items()
        ):
            raise self._records.refusal(
                "usage_or_configuration_error",
                2,
                "gradient snapshot configuration, generation, fingerprint or producer differs",
            )
