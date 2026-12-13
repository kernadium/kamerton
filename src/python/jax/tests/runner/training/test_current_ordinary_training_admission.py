"""Complete training-input admission failures remain pre-execution refusals."""

import hashlib
import json
from pathlib import Path
from typing import Literal

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference

from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.runner._update_evidence import _reader
from runner.graph.test_current_ordinary_graph import _standing
from runner.training.test_current_ordinary_training import (
    TrainingSettings,
    _initial,
    _later_sources,
    _put,
    _run,
    _source,
    _training_document,
)


class WhenOrdinaryTrainingAuthenticatesEveryInput:
    @pytest.mark.parametrize(
        "fault",
        (
            pytest.param("generation", id="generation"),
            pytest.param("counter", id="counter"),
        ),
    )
    def should_refuse_tampered_producer_authority_when_later_state_bytes_remain_authentic(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str
    ) -> None:
        # Given: real later artifacts but a self-consistently authenticated tampered producer report
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        first = _run(tmp_path, _training_document(tmp_path, initial))
        assert first.exit_code == 0
        producer = json.loads((tmp_path / "trained/report.json").read_bytes())
        producer["provenance"]["update_evidence"]["after"][
            "parameter_generation_id" if fault == "generation" else "update_count"
        ] = "0" * 64 if fault == "generation" else "2"
        reference = _put(
            tmp_path,
            "parameter_state_report",
            rfc8785.dumps(producer),
            ("kamerton:engine_protocol:1.0", "application/json"),
        )
        later = _later_sources(initial, first, tmp_path / "trained/report.json")
        later = (
            *(item for item in later if item.name != "parameter_state_report"),
            RequestArtifactReference(**reference),
        )
        document = _training_document(tmp_path, later, destination="refused-later")
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: pytest.fail("tampered producer allocated"),
        )

        # When: ordinary later-state admission joins independent descriptor/count authority
        report = _run(tmp_path, document)

        # Then: no report assertion replaces the independent state transaction
        assert report.exit_code == 2 and not report.outputs

    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_blockwise_adamw8bit"),
        ),
    )
    @pytest.mark.parametrize(
        "route",
        (
            pytest.param(("fp32", "jax_grad"), id="fp32-jax_grad"),
            pytest.param(("bf16", "jax_grad"), id="bf16-jax_grad"),
        ),
    )
    @pytest.mark.parametrize(
        "loss",
        (
            pytest.param("mean_squared_error", id="mean_squared_error"),
            pytest.param("softmax_cross_entropy", id="softmax_cross_entropy"),
        ),
    )
    def should_publish_one_then_two_updates_when_actual_process_consumes_later_authority(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        variant: OptimizerVariant,
        loss: Literal["mean_squared_error", "softmax_cross_entropy"],
        route: tuple[Literal["fp32", "bf16"], Literal["jax_grad"]],
    ) -> None:
        # Given: actual init artifacts and explicit CPU standing only at the physical boundary
        _standing(monkeypatch)
        compute, mode = route
        initial = _initial(tmp_path, variant)
        document = _training_document(
            tmp_path, initial, settings=TrainingSettings(variant, loss, compute, mode=mode)
        )

        # When: actual process train-step publishes and its exact report authorizes a later update
        first = _run(tmp_path, document)
        assert first.exit_code == 0, (tmp_path / "trained/report.json").read_text()
        later = _later_sources(initial, first, tmp_path / "trained/report.json")
        second = _run(
            tmp_path,
            _training_document(
                tmp_path,
                later,
                destination="trained-again",
                settings=TrainingSettings(variant, loss, compute, mode=mode),
            ),
        )

        # Then: complete roles and independent generation/counter/content joins remain valid
        assert second.exit_code == 0, (tmp_path / "trained-again/report.json").read_text()
        for expected_count, report, destination in (
            (1, first, "trained"),
            (2, second, "trained-again"),
        ):
            assert len(report.outputs) == 7
            authority = _reader.update_authority(
                json.loads((tmp_path / destination / "report.json").read_bytes())
            )
            assert authority.after_count == expected_count
            assert authority.before_generation != authority.after_generation
            for reference in report.outputs:
                payload = (tmp_path / reference.path).read_bytes()
                assert (
                    len(payload) == int(reference.byte_count)
                    and hashlib.sha256(payload).hexdigest() == reference.sha256
                )

    def should_match_two_single_steps_when_train_keeps_state_resident_between_pairs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: one complete initial authority reused by two equivalent process compositions
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        first = _run(tmp_path, _training_document(tmp_path, initial))
        assert first.exit_code == 0, (tmp_path / "trained/report.json").read_text()
        second = _run(
            tmp_path,
            _training_document(
                tmp_path,
                _later_sources(initial, first, tmp_path / "trained/report.json"),
                destination="trained-again",
            ),
        )

        # When: ordinary train consumes two contiguous pairs and publishes only final state
        sequence = _run(
            tmp_path,
            _training_document(
                tmp_path,
                initial,
                verb="train",
                destination="sequence",
                settings=TrainingSettings(steps=2),
            ),
        )

        # Then: exact final state/generation equals the two process train-step composition
        assert second.exit_code == sequence.exit_code == 0, (
            tmp_path / "sequence/report.json"
        ).read_text()
        prior = {item.name: item for item in second.outputs}
        for reference in sequence.outputs:
            assert (tmp_path / reference.path).read_bytes() == (
                tmp_path / prior[reference.name].path
            ).read_bytes()
        authority = _reader.update_authority(
            json.loads((tmp_path / "sequence/report.json").read_bytes())
        )
        assert authority.after_count == 2
        assert (
            len(
                json.loads((tmp_path / "sequence/report.json").read_bytes())["provenance"][
                    "train_steps"
                ]
            )
            == 2
        )

    @pytest.mark.parametrize(
        "fault",
        (
            pytest.param("freeze", id="freeze"),
            pytest.param("late-target", id="late-target"),
            pytest.param("descriptor", id="descriptor"),
        ),
    )
    def should_publish_only_refusal_report_when_complete_host_admission_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str
    ) -> None:
        # Given: actual initial artifacts and a malformed complete train request
        _standing(monkeypatch)
        initial = _initial(tmp_path, "adamw32")
        document = _training_document(
            tmp_path,
            initial,
            verb="train",
            destination="refused",
            settings=TrainingSettings(steps=2),
        )
        references = {item["name"]: item for item in document["inputs"]}
        if fault == "freeze":
            references["freeze_selection"].update(
                _put(
                    tmp_path,
                    "freeze_selection",
                    b'{"frozen_cohort_ordinals":["00"]}',
                    ("kamerton:engine_protocol:1.0", "application/json"),
                )
            )
        elif fault == "late-target":
            references["step_00000001_target"].update(
                _source(
                    tmp_path, "step_00000001_target", "target", "mean_squared_error", float("nan")
                )
            )
        else:
            descriptor = json.loads((tmp_path / references["optimizer_state"]["path"]).read_bytes())
            descriptor["parameter_generation_id"] = "0" * 64
            references["optimizer_state"].update(
                _put(
                    tmp_path,
                    "optimizer_state",
                    rfc8785.dumps(descriptor),
                    ("kamerton:optimizer_state:1.0", "application/json"),
                )
            )
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: pytest.fail("malformed train allocated"),
        )

        # When: actual process authenticates every input and complete initial lineage
        report = _run(tmp_path, document)

        # Then: no earlier batch executes or exposes partial artifacts
        assert report.exit_code == (3 if fault == "late-target" else 2)
        assert not report.outputs
        assert tuple(path.name for path in (tmp_path / "refused").iterdir()) == ("report.json",)
