"""Owned native-cache producer joins over existing report, source and codec projections."""

from kamerton_python_shared.producer_records.reader import CacheProducerReader
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from .._ordinary_admission import resolved_execution
from .._ordinary_artifacts import read_artifact as read_authenticated_artifact
from .._transaction_identity import payload_inventory_reader
from .._update_evidence import _reader

cache_producer = CacheProducerReader(
    _reader,
    (
        read_authenticated_artifact,
        PROTOCOL_FORMAT,
    ),
    (
        resolved_execution,
        payload_inventory_reader.read,
    ),
)
