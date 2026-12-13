"""Single-fault controls for persisted event bytes and reset-producer/state lineage joins."""

import hashlib
import json
from pathlib import Path

import pytest
import rfc8785

from kamerton_triton.optimizer.reset_records import POST_RESET_GENERATION_DOMAIN
from kamerton_triton.runner.training import ordinary_train_step
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.reset.reset_history_test_support import reset_training_document


class WhenOneHistoricalResetBindingIsInvalid:
    @pytest.mark.parametrize(
        "mutation,code,message",
        (
            ("noncanonical", 4, "neuron reset event bytes must be canonical RFC 8785 JSON"),
            ("missing-field", 4, "neuron reset event fields are incomplete or unknown"),
            ("seed", 4, "neuron reset event parameter_seed does not match the graph"),
            (
                "generation",
                2,
                "reset event generation differs from its authenticated python_triton projection",
            ),
            (
                "material",
                2,
                "reset event material digest differs from python_triton rematerialization",
            ),
            (
                "initialization",
                2,
                "reset event initialization, optimizer or post-ledger identity differs",
            ),
            (
                "optimizer",
                2,
                "reset event initialization, optimizer or post-ledger identity differs",
            ),
            (
                "post-ledger",
                2,
                "reset event initialization, optimizer or post-ledger identity differs",
            ),
            ("pre-ledger", 2, "reset event does not bind the exact ledger predecessor"),
            (
                "selected-generation",
                2,
                "reset event selected generations differ from the current ledger",
            ),
            ("report-event", 2, "reset producer event differs from supplied last_reset_event"),
            (
                "report-parameters",
                2,
                "producer next-state output differs from supplied current artifact",
            ),
            (
                "report-action",
                2,
                "reset producer event action, initialization or ledger binding differs",
            ),
        ),
        ids=(
            "noncanonical",
            "missing-field",
            "seed",
            "generation",
            "material",
            "initialization",
            "optimizer",
            "post-ledger",
            "pre-ledger",
            "selected-generation",
            "report-event",
            "report-parameters",
            "report-action",
        ),
    )
    def should_refuse_before_any_training_or_next_state_publication(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
        code: int,
        message: str,
    ) -> None:
        # Given: actual reset state with exactly one malformed or mismatched evidence binding.
        document, _ = reset_training_document(tmp_path, monkeypatch)
        references = {item["name"]: item for item in document["inputs"]}
        reference = references["last_reset_event"]
        event = json.loads((tmp_path / reference["path"]).read_bytes())
        if mutation.startswith("report-"):
            reference = references["parameter_state_report"]
            producer = json.loads((tmp_path / reference["path"]).read_bytes())
            if mutation == "report-action":
                producer["request_sha256"] = "a" * 64
            else:
                role = "neuron_reset_event" if mutation == "report-event" else "next_parameters"
                next(item for item in producer["outputs"] if item["name"] == role)["sha256"] = (
                    "a" * 64
                )
            replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        else:
            if mutation == "missing-field":
                del event["policy_identity_sha256"]
            elif mutation == "material":
                event["selected_slices"][0]["reset_slice_sha256"]["up_projection_row"] = "a" * 64
            elif mutation in ("post-ledger", "pre-ledger"):
                event[mutation.replace("-ledger", "_neuron_reset_generation_ledger_sha256")] = (
                    "a" * 64
                )
            elif mutation == "selected-generation":
                ledger_reference = references["neuron_reset_ledger"]
                ledger = json.loads((tmp_path / ledger_reference["path"]).read_bytes())
                ledger["neuron_reset_generation_entries"][0]["neuron_reset_generation"] = 2
                replace_payload(tmp_path, ledger_reference, rfc8785.dumps(ledger))
                descriptor_reference = references["optimizer_state"]
                descriptor = json.loads((tmp_path / descriptor_reference["path"]).read_bytes())
                descriptor["neuron_reset_generation_ledger"] = {
                    key: ledger_reference[key] for key in ("byte_count", "sha256")
                }
                replace_payload(tmp_path, descriptor_reference, rfc8785.dumps(descriptor))
                event["post_neuron_reset_generation_ledger_sha256"] = ledger_reference["sha256"]
            elif mutation in ("seed", "generation", "initialization", "optimizer"):
                key, value = {
                    "seed": ("parameter_seed", "0x000000000000ffff"),
                    "generation": ("post_parameter_generation_id", "a" * 64),
                    "initialization": ("initialization_event_identity_sha256", "a" * 64),
                    "optimizer": ("optimizer_variant", "hybrid_blockwise_adamw8bit"),
                }[mutation]
                event[key] = value
            if mutation not in ("generation", "missing-field", "noncanonical"):
                projection = {
                    key: value
                    for key, value in event.items()
                    if key != "post_parameter_generation_id"
                }
                event["post_parameter_generation_id"] = hashlib.sha256(
                    POST_RESET_GENERATION_DOMAIN + rfc8785.dumps(projection)
                ).hexdigest()
            payload = rfc8785.dumps(event) + (b" " if mutation == "noncanonical" else b"")
            replace_payload(tmp_path, reference, payload)

        def forbidden(*_arguments: object) -> None:
            pytest.fail("invalid history reached training")

        monkeypatch.setattr(ordinary_train_step, "execute_native_training", forbidden)
        # When: ordinary train-step authenticates event bytes and complete state lineage.
        report = ordinary_train_step.execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "after-reset/report.json"
        )
        # Then: the exact failure is report-only, before numerical work or state adoption.
        assert report.exit_code == code and report.outputs == (), report.error
        assert report.error is not None and report.error.message == message
        assert list((tmp_path / "after-reset").iterdir()) == [tmp_path / "after-reset/report.json"]
