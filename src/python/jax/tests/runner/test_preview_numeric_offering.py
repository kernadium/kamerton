"""Preview dispatch preserves precision routes without an extra mode selector."""

import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_jax.runner import __main__ as entry
from kamerton_jax.runner._ordinary_report import ordinary_report
from runner.test_current_ordinary_init import _document


class WhenBf16IsRequestedFromPreview:
    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("init", id="initialization"),
            pytest.param("forward", id="forward"),
            pytest.param("selftest", id="selftest"),
        ),
    )
    def should_dispatch_without_a_mode_guard_when_bf16_is_requested(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str
    ) -> None:
        # Given: a complete BF16 request and a synthetic executor, not numerical proof.
        document = _document(tmp_path, None)
        document["verb"] = verb
        configuration = cast(dict[str, dict[str, str]], document["configuration"])
        for section in (
            cast(dict[str, str], document["requested_execution"]),
            configuration["execution_configuration"],
        ):
            section["compute_dtype"] = "bf16"
            section["storage_dtype"] = "bf16"

        observed: list[bytes] = []

        def capture(payload: bytes, _directory: Path, _report_path: Path) -> EngineReport:
            observed.append(payload)
            return ordinary_report(parse_request(payload), (), None)

        monkeypatch.setitem(entry._IMPLEMENTED, verb, capture)
        # When: the public process dispatcher handles the request.
        report = entry.execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: the exact executor was reached without making an actual runtime/success claim.
        assert observed == [json.dumps(document).encode()]
        assert report.requested_execution.compute_dtype == "bf16"
        assert report.capabilities is None and report.refusal is None
