"""Direct shared representation binding for the JAX runner request facade."""

import hashlib
from typing import Any, cast

import rfc8785
from kamerton_canonical.runner.protocol.request_records import parse_request as shared_parse_request

from kamerton_jax.runner import __all__ as runner_exports
from kamerton_jax.runner import parse_request


def _request_payload() -> bytes:
    document: dict[str, object] = {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "jax-request-1",
        "verb": "future-verb",
        "output_directory": "outputs",
        "requested_execution": {
            "engine_id": "deferred",
            "backend_id": "deferred",
            "provider_id": "deferred",
            "configuration_id": "deferred",
            "target_id": "deferred",
            "device_id": "deferred",
            "master_dtype": "deferred",
            "compute_dtype": "deferred",
            "accumulation_dtype": "deferred",
            "storage_dtype": "deferred",
            "materialization_permission": "deferred",
        },
        "allow_substitution": False,
        "configuration": {},
        "inputs": [],
        "expected_outputs": [],
    }
    return rfc8785.dumps(cast(Any, document))


class WhenJaxRunnerParsesRequest:
    def should_use_shared_parser(self) -> None:
        # Given: one closed envelope whose semantic identities await runner admission
        payload = _request_payload()

        # When: the JAX runner facade invokes parse_request
        request = parse_request(payload)

        # Then: it directly uses the shared parser and retains its canonical identity
        assert parse_request is shared_parse_request
        assert request.verb == "future-verb"
        assert request.request_sha256 == hashlib.sha256(payload).hexdigest()

    def should_leave_cancellation_explicitly_deferred(self) -> None:
        # Given: cancellation has no admitted public JAX executor or receipt.
        # When: the existing facade export inventory is examined.
        # Then: none of the proposed cancellation symbols is advertised as operative.
        assert not {
            "cancel",
            "OrderedBatchCancellationSource",
            "OrderedBatchCancellationReceipt",
        }.intersection(runner_exports)
