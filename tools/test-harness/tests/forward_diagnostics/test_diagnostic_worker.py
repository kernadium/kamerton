"""Exercise the normal forward pipe and FINISH on a synthetic engine, not as a timing result."""

from contextlib import closing
from functools import partial
from pathlib import Path

import pytest
from forward_session.session_repo_support import forward_session_repository
from kamerton_benchmark.forward_diagnostics import diagnostic_session
from kamerton_benchmark.forward_diagnostics.diagnostic import collect_forward_diagnostic
from kamerton_benchmark.forward_diagnostics.diagnostic_plan import diagnose_forward_plan
from kamerton_benchmark.jsonio import canonical_json_bytes, load_json, require_object
from kamerton_benchmark.storage.store import FileStore
from measurement_state.state_records_support import bind_records_runtime

_ACKNOWLEDGED_FORWARDS = 2


def test_should_finish_real_worker_protocol_and_discard_artifacts_when_forward_is_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real supervisor and pipe to a synthetic CPU engine, with a clock for two forwards.
    fake = forward_session_repository(tmp_path)
    plan = load_json(fake.plan, "fixture plan")
    plan["report_kind"] = "correctness"
    require_object(plan["measurement_parameters"], "parameters").pop("state_retention", None)
    fake.plan.write_bytes(canonical_json_bytes(plan))
    bind_records_runtime(monkeypatch)
    ticks = iter((0, 0, 1_000_000_000))
    monkeypatch.setattr(
        diagnostic_session,
        "collect_forward_diagnostic",
        partial(collect_forward_diagnostic, clock_ns=ticks.__next__),
    )
    # When: the diagnostic uses the prepared profile and ordinary RUN and FINISH messages.
    with closing(FileStore(fake.root / "build/benchmark/diagnostic")) as store:
        record = diagnose_forward_plan(fake.root, fake.plan, store, 1)
        # Then: only the returned disposition survives; there is no result bundle to publish.
        assert not list(store.root.iterdir())
    assert record["completed_forwards"] == _ACKNOWLEDGED_FORWARDS
    assert record["publication_eligible"] is False
