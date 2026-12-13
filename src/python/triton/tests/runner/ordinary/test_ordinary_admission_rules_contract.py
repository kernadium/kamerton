"""Given/When/Then contract for the shared ordinary admission rules, each with a negative control.

admit_state_configuration, require_resolved_route and pinned_destinations are exercised directly
on real parsed requests; no engine, device or artifact read is involved.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_python_shared.runner.artifact_formats import (
    TENSORPACK_CONTRACT,
    TENSORPACK_MEDIA_TYPE,
)

from kamerton_triton.configuration import LossIdentity
from kamerton_triton.engine._execution_route import UnsupportedExecutionRouteError
from kamerton_triton.runner import _ordinary_admission as admission
from kamerton_triton.runner._ordinary_admission import (
    OutputRefusals,
    admit_state_configuration,
    pinned_destinations,
    require_resolved_route,
)
from kamerton_triton.runner._ordinary_errors import ForwardRequestError
from kamerton_triton.runner._ordinary_publication import ForwardPublication
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document

_REFUSALS = OutputRefusals(
    wrong_format="probe output format differs",
    repeated_destination="probe output destination repeats",
)
_TENSORPACK = (TENSORPACK_CONTRACT, TENSORPACK_MEDIA_TYPE)


def _parsed(document: dict[str, object]) -> ParsedRequest:
    return parse_request(json.dumps(document).encode())


def _refusal(action: Callable[[], object]) -> ForwardRequestError | None:
    try:
        action()
    except ForwardRequestError as error:
        return error
    return None


def _publication(request: ParsedRequest, directory: Path) -> ForwardPublication:
    return ForwardPublication(
        request.output_directory, directory, directory / "outputs/report.json"
    )


def _loss_request(directory: Path, *, repeated_path: bool) -> ParsedRequest:
    document = request_document(directory, loss=LossIdentity.MEAN_SQUARED_ERROR)
    if repeated_path:
        outputs = cast(list[dict[str, str]], document["expected_outputs"])
        outputs[1]["path"] = outputs[0]["path"]
    return _parsed(document)


class WhenAStateVerbEnvelopeIsAdmitted:
    def should_refuse_a_request_for_another_verb(self, tmp_path: Path) -> None:
        # Given: a current ordinary request whose verb is forward
        request = _parsed(request_document(tmp_path))

        # When: the train-step envelope admission reads it
        with pytest.raises(ForwardRequestError) as raised:
            admit_state_configuration(request, "train")

        # Then: the verb mismatch is a usage refusal with the verb's own text
        assert (raised.value.status, raised.value.exit_code) == ("usage_or_configuration_error", 2)
        assert str(raised.value) == "only the current ordinary train request is accepted"

    def should_refuse_a_configuration_that_is_not_an_object(self, tmp_path: Path) -> None:
        # Given: a current forward request whose configuration is a JSON array
        document = request_document(tmp_path)
        document["configuration"] = [1, 2]
        request = _parsed(document)

        # When: the envelope admission reads it
        with pytest.raises(ForwardRequestError) as raised:
            admit_state_configuration(request, "forward")

        # Then: the state verbs' missing-identity text is used
        assert str(raised.value) == "forward requires an identity and complete configuration"

    def should_parse_the_configuration_of_a_current_request(self, tmp_path: Path) -> None:
        # Given: a complete current forward request
        request = _parsed(request_document(tmp_path))

        # When: the envelope admission reads it
        configuration = admit_state_configuration(request, "forward")

        # Then: the configuration object is authenticated and parsed with the requested identity
        execution = configuration.execution_configuration
        assert execution.configuration_id == request.requested_execution.configuration_id
        assert execution.device_id == request.requested_execution.device_id


class WhenAResolvedRouteIsRequired:
    def should_refuse_an_execution_that_differs_from_the_configuration(
        self, tmp_path: Path
    ) -> None:
        # Given: a request whose requested execution names another device than its configuration
        document = request_document(tmp_path)
        cast(dict[str, object], document["requested_execution"])["device_id"] = "other-device"
        request = _parsed(document)
        configuration = admit_state_configuration(request, "forward")

        # When: the resolved route is required
        with pytest.raises(ForwardRequestError) as raised:
            require_resolved_route(request, configuration, "forward")

        # Then: the identity mismatch is a usage refusal
        assert (
            str(raised.value) == "requested execution differs from the authenticated configuration"
        )

    def should_refuse_an_identity_other_than_the_resolved_candidate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a consistent request whose resolved python_triton candidate is a different identity
        request = _parsed(request_document(tmp_path))
        configuration = admit_state_configuration(request, "forward")
        other = replace(request.requested_execution, device_id="other-device")
        monkeypatch.setattr(admission, "resolved_execution", lambda _request: other)

        # When: the resolved route is required
        with pytest.raises(ForwardRequestError) as raised:
            require_resolved_route(request, configuration, "forward")

        # Then: the verb's execution-identity route is refused as not activated
        assert (raised.value.status, raised.value.exit_code) == ("failed", 1)
        assert str(raised.value) == "route is not activated: forward.execution_identity"

    def should_refuse_an_unimplemented_numeric_route_with_its_cause(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a consistent request whose numeric route the engine declares unimplemented
        request = _parsed(request_document(tmp_path))
        configuration = admit_state_configuration(request, "forward")
        cause = UnsupportedExecutionRouteError("probe route")

        def refuse(_configuration: object) -> None:
            raise cause

        monkeypatch.setattr(admission, "require_execution_route", refuse)

        # When: the resolved route is required
        with pytest.raises(ForwardRequestError) as raised:
            require_resolved_route(request, configuration, "forward")

        # Then: the numeric route is refused as not activated and chains the engine's reason
        assert str(raised.value) == "route is not activated: forward.numeric_route"
        assert raised.value.__cause__ is cause

    def should_accept_the_configured_python_triton_route(self, tmp_path: Path) -> None:
        # Given: a consistent request for the implemented fp32 route of the python_triton candidate
        request = _parsed(request_document(tmp_path))
        configuration = admit_state_configuration(request, "forward")

        # When: the resolved route is required
        refusal = _refusal(lambda: require_resolved_route(request, configuration, "forward"))

        # Then: nothing is refused
        assert refusal is None


class WhenOutputDestinationsArePinned:
    def should_refuse_an_output_with_another_format(self, tmp_path: Path) -> None:
        # Given: declared outputs and a verb whose output format differs from the declaration
        request = _loss_request(tmp_path, repeated_path=False)
        formats = {"output": ("other-contract", TENSORPACK_MEDIA_TYPE), "loss": _TENSORPACK}

        # When: the destinations are pinned
        with pytest.raises(ForwardRequestError) as raised:
            pinned_destinations(
                request,
                formats,
                tmp_path,
                publication=_publication(request, tmp_path),
                refusals=_REFUSALS,
            )

        # Then: the verb's own wrong-format text is used
        assert str(raised.value) == "probe output format differs"

    def should_refuse_two_outputs_at_one_destination(self, tmp_path: Path) -> None:
        # Given: two declared outputs that name the same path
        request = _loss_request(tmp_path, repeated_path=True)
        formats = {"output": _TENSORPACK, "loss": _TENSORPACK}

        # When: the destinations are pinned
        with pytest.raises(ForwardRequestError) as raised:
            pinned_destinations(
                request,
                formats,
                tmp_path,
                publication=_publication(request, tmp_path),
                refusals=_REFUSALS,
            )

        # Then: the verb's own repeated-destination text is used
        assert str(raised.value) == "probe output destination repeats"

    def should_pin_distinct_destinations_in_declaration_order(self, tmp_path: Path) -> None:
        # Given: two declared outputs with their verb's format at distinct paths
        request = _loss_request(tmp_path, repeated_path=False)
        formats = {"output": _TENSORPACK, "loss": _TENSORPACK}

        # When: the destinations are pinned
        destinations = pinned_destinations(
            request,
            formats,
            tmp_path,
            publication=_publication(request, tmp_path),
            refusals=_REFUSALS,
        )

        # Then: each declaration keeps its own destination, in order
        assert [path.name for path in destinations] == ["output.tpk", "loss.tpk"]
