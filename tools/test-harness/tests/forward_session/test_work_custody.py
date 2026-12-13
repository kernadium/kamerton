"""Actual small data operands and ordinary count controls, never a native speed claim."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from inference.test_benchmark_inference_output_loss import _execution, _fixture
from kamerton_benchmark.forward_session.parameters import session_settings
from kamerton_benchmark.forward_session.time_budget_collection import preflight_time_budget
from kamerton_benchmark.jsonio import BenchmarkError, load_json, require_array, require_object
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    inference_input_references,
    validate_inference_cycle,
)
from kamerton_benchmark.measurement.measurement_output_loss import (
    final_output_loss,
    retain_final_output,
)
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.storage.store import FileStore

from .session_repo_support import forward_session_repository
from .support import time_budget_parameters


def test_should_join_cumulative_final_target_when_warm_work_changes_cycle_cursor(
    tmp_path: Path,
) -> None:
    # Given: Four different targets; three warm forwards plus seven measured forwards.
    count = 3 + 7
    with closing(FileStore(tmp_path / "store")) as store:
        bundle, sample, profile = _fixture(store, "bf16", count)
        # When: The finite request includes the full allowance and final target from that cursor.
        control = inference_input_references(profile, count)
        retain_final_output(store, bundle, sample, profile, _execution("bf16"))
        loss = final_output_loss(bundle, sample, profile, _execution("bf16"), count)
        # Then: Warm+measured counts do not reset, and a measured-only target join refuses.
        assert "forward_sequence_control" in control
        assert loss["value"] == 1.0 and loss["final_ordinal"] == count - 1
        with pytest.raises(BenchmarkError, match="post-clock final output loss failed"):
            final_output_loss(bundle, sample, profile, _execution("bf16"), 7)


@pytest.mark.parametrize("measured", [False, True], ids=["False", "True"])
def test_should_count_session_transcripts_when_actual_workload_budget_is_preflighted(
    tmp_path: Path, measured: bool
) -> None:
    # Given: Real small TensorPacks and an explicit authored plan, with no native invocation.
    fake = forward_session_repository(tmp_path)
    plan = load_json(fake.plan, "plan")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    profile = load_json(
        fake.root / str(require_object(cell["training_profile"], "profile")["path"]), "profile"
    )
    declared = time_budget_parameters()
    declared["inference_cycle_length"] = 4
    validate_inference_cycle(profile, declared)
    work = (
        cast(
            BenchmarkPlan,
            SimpleNamespace(
                measurement_parameters=declared,
                report_kind="benchmark" if measured else "correctness",
            ),
        ),
        cast(BenchmarkCell, SimpleNamespace(requested_execution={})),
    )
    # When: The existing lower-bound accounting includes actual session exchange files.
    with closing(FileStore(tmp_path / "history")) as history:
        preflight_time_budget(work, profile, [], history, None)
        session_settings(declared)["evidence_file_limit"] = 1
        # Then: Correctness transcripts cannot escape declared retention limits either.
        with pytest.raises(BenchmarkError):
            preflight_time_budget(work, profile, [], history, None)
