"""Apply rejects unauthenticated gradients before device work and publishes failures atomically."""

import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_python_shared.training import apply_execution as training_apply_execution

from kamerton_triton.runner.training import optimizer_step, ordinary_apply_optimizer
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from tests.optimizer.state.optimizer_state_test_support import FixedOptimizerProgramOperations
from tests.runner.ordinary.apply.ordinary_apply_test_support import (
    apply_document,
    producer_document,
    replace_producer,
)
from tests.runner.ordinary.train.test_ordinary_train_step_lineage_contract import _mutate


def _forbid(*_args: object, **_kwargs: object) -> object:
    pytest.fail("invalid apply reached numerical execution")


class WhenApplyAuthenticatesItsInputs:
    @pytest.mark.parametrize(
        "mutation",
        [
            "status",
            "exit_code",
            "verb",
            "generation",
            "fingerprint",
            "configuration",
            "producer",
            "execution",
            "missing_snapshot",
            "unknown_snapshot",
            "source_input",
            "target",
            "gradient",
            "parameters",
            "update",
            "missing_target",
            "missing_input",
        ],
        ids=(
            "status",
            "exit-code",
            "verb",
            "generation",
            "fingerprint",
            "configuration",
            "producer",
            "execution",
            "missing-snapshot",
            "unknown-snapshot",
            "source-input",
            "target",
            "gradient",
            "parameters",
            "update",
            "missing-target",
            "missing-input",
        ),
    )
    def should_reject_rehashed_gradient_producer_mismatches_before_upload(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: valid outer report bytes with one inconsistent inner authority
        document = apply_document(tmp_path, monkeypatch)
        producer = producer_document(tmp_path, document)
        snapshot = producer["provenance"]["snapshots"][0]
        if mutation in ("status", "exit_code", "verb"):
            producer[mutation] = {"status": "failed", "exit_code": 1, "verb": "forward"}[mutation]
        elif mutation in ("generation", "fingerprint", "configuration"):
            key = {
                "generation": "parameter_generation_id",
                "fingerprint": "parameter_fingerprint_sha256",
                "configuration": "configuration_sha256",
            }[mutation]
            snapshot[key] = "00" * 32
        elif mutation == "producer":
            snapshot["producer_identity"] = {"foreign_build": True}
        elif mutation == "execution":
            snapshot["execution_identities"]["requested_execution"]["backend"] = "foreign"
        elif mutation == "missing_snapshot":
            producer["provenance"]["snapshots"] = []
        elif mutation == "unknown_snapshot":
            snapshot["unknown"] = None
        elif mutation in ("source_input", "target"):
            identity = (
                snapshot["input_artifact_identities"][0]
                if mutation == "source_input"
                else snapshot["target_artifact_identity"]
            )
            identity["sha256"] = "00" * 32
        elif mutation in ("gradient", "parameters"):
            role, side = (
                ("gradient_snapshot", "outputs")
                if mutation == "gradient"
                else ("parameters", "inputs")
            )
            next(item for item in producer[side] if item["name"] == role)["sha256"] = "00" * 32
        elif mutation == "update":
            producer["provenance"]["update_evidence"]["after"]["update_count"] = "9"
        else:
            role = mutation.removeprefix("missing_")
            producer["inputs"] = [item for item in producer["inputs"] if item["name"] != role]
        replace_producer(tmp_path, document, producer)
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        # When: the original producer and current request are joined
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: only the classified failure report exists
        expected_code = (
            4
            if mutation
            in (
                "status",
                "exit_code",
                "missing_snapshot",
                "unknown_snapshot",
                "execution",
                "missing_target",
                "missing_input",
            )
            else 2
        )
        assert report.exit_code == expected_code, report.error
        assert report.outputs == ()
        assert list((tmp_path / "applied").iterdir()) == [tmp_path / "applied/report.json"]

    @pytest.mark.parametrize(
        "mutation",
        [
            "model",
            "initial_parameter",
            "initial_state",
            "seed",
            "ledger",
            "generation",
            "later_update",
            "noninitial_moment",
            "incompatible_beta",
        ],
        ids=(
            "model",
            "initial-parameter",
            "initial-state",
            "seed",
            "ledger",
            "generation",
            "later-update",
            "noninitial-moment",
            "incompatible-beta",
        ),
    )
    def should_reject_incompatible_state_and_initialization_joins(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: a rehashed mismatch in one existing state/lineage contract
        document = apply_document(tmp_path, monkeypatch)
        _, expected_code = _mutate(tmp_path, document, mutation)
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        # When: state and authenticated gradient authority are joined
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: no numerical computation or next-state publication occurs
        assert report.exit_code == expected_code, report.error
        assert report.outputs == ()


class WhenApplyPublicationFails:
    @pytest.mark.parametrize("failure", ["program", "alias"], ids=("program", "alias"))
    def should_leave_inputs_unchanged_when_native_program_completion_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure: str,
    ) -> None:
        # Given: native loaded owners and a failing or aliasing existing program receipt
        document = apply_document(tmp_path, monkeypatch)
        originals = {
            item["path"]: (tmp_path / item["path"]).read_bytes() for item in document["inputs"]
        }
        programs = FixedOptimizerProgramOperations(
            fail_on_call=2 if failure == "program" else None,
            alias_on_call=2 if failure == "alias" else None,
        )
        monkeypatch.setattr(optimizer_step, "TorchOptimizerStepDeviceOperations", lambda: programs)
        # When: the real resident optimizer encounters the invalid device completion
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: it exposes no partially updated state, and source files retain their exact bytes
        assert len(programs.requests) == 2
        assert report.exit_code == 1, report.error
        assert report.outputs == ()
        assert all((tmp_path / path).read_bytes() == payload for path, payload in originals.items())

    @pytest.mark.parametrize(
        "stage",
        [
            "admit_apply",
            "producer_facts",
            "authenticate_apply_inputs",
            "execute_apply",
            "_declared_artifacts",
            "state_identity",
        ],
        ids=("admission", "producer", "inputs", "native", "artifacts", "evidence"),
    )
    def should_classify_faults_at_real_post_destination_stages(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        stage: str,
    ) -> None:
        # Given: every predecessor has a valid real fixture, and one reached stage raises
        document = apply_document(tmp_path, monkeypatch)
        reached = []

        def fault(*_args: object, **_kwargs: object) -> object:
            reached.append(stage)
            raise RuntimeError("injected apply stage failure")

        monkeypatch.setattr(
            training_apply_execution if stage == "state_identity" else ordinary_apply_optimizer,
            stage,
            fault,
        )
        # When: the operation crosses the selected real stage
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: the injected fault was reached and converted into the actual failed report
        assert reached == [stage]
        assert report.exit_code == 1, report.error
        assert report.outputs == ()

    @pytest.mark.parametrize(
        "link_number", range(1, 6), ids=("parameters", "state", "state-pack", "ledger", "report")
    )
    def should_rollback_every_owned_artifact_and_publish_only_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        link_number: int,
    ) -> None:
        # Given: a real complete native transaction and failure at each create-once link
        document = apply_document(tmp_path, monkeypatch)
        original = os.link
        calls = 0

        def fail_link(source: object, destination: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == link_number:
                raise OSError("injected apply publication failure")
            original(cast(str, source), cast(str, destination), **cast(dict[str, Any], kwargs))

        monkeypatch.setattr(os, "link", fail_link)
        # When: an artifact or report-last publication fails
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: partial state is not visible or claimed
        assert report.exit_code == 4, report.error
        assert report.outputs == ()
        assert list((tmp_path / "applied").iterdir()) == [tmp_path / "applied/report.json"]
