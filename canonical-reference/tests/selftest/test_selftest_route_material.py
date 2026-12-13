"""Retained route-fixture projection preserves observable sites and optimizer schemas."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from pytest import MonkeyPatch

import kamerton_canonical.runner.selftest.selftest_route_material as material
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest
from tests.selftest.selftest_generation_test_support import (
    generate_selftest_for_test,
    generation_identity,
)

_ROOT = Path(__file__).resolve().parents[3]


class WhenSelftestRouteMaterialIsGenerated:
    def should_retain_both_phases_and_both_optimizer_variants_in_their_owned_order(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: the shared materializer and the current authenticated independent answer store
        generated = generate_selftest_for_test(monkeypatch)

        # When: engine-neutral declarations are read before any admitted route is attached
        document = json.loads(generated.bundle.snapshot()[generated.manifest_reference.path])
        templates = document["route_templates"]
        # Then: graph phases retain observable sites; each optimizer variant retains four applies
        assert [(item["row"]["fixture_id"], item["numeric_mode"]) for item in templates] == [
            (name, mode)
            for name in ("graph_case1a_forward_backward", "optimizer_apply_kat")
            for mode in ("bf16", "fp32")
        ]
        for template in templates[:2]:
            entries = template["row"]["comparison"]["comparisons"]
            assert {entry["phase"] for entry in entries} == {
                "canonical_forward_v1",
                "canonical_backward_v1",
            }
            assert any(entry["comparison_id"] == "loss" for entry in entries)
            assert not any("rms_square" in entry["comparison_id"] for entry in entries)
            assert all(
                entry["tolerance_decision"] == {"decision_id": "TOL-001"} for entry in entries
            )
        for template in templates[2:]:
            variants = template["row"]["comparison"]["variants"]
            assert [variant["optimizer_variant"] for variant in variants] == [
                "adamw32",
                "hybrid_blockwise_adamw8bit",
            ]
            for variant in variants:
                assert [step["exact_update_count"] for step in variant["steps"]] == [
                    "1",
                    "2",
                    "3",
                    "4",
                ]
                for step in variant["steps"]:
                    assert list(step["expected_state"]) == [
                        "neuron_reset_ledger",
                        "optimizer_state",
                        "optimizer_state_tensorpack",
                        "parameters",
                    ]
                    assert [group["group"] for group in step["groups"]] == [
                        "master_parameters",
                        "first_moments",
                        "second_moments",
                        "first_beta_product",
                        "second_beta_product",
                    ]
                    assert all(
                        "phase" not in entry
                        for group in step["groups"]
                        for entry in group["comparisons"]
                    )

    @pytest.mark.parametrize(
        "fault",
        ["decision-id", "missing-site"],
        ids=("decision-id", "missing-site"),
    )
    def should_refuse_inconsistent_tolerance_identity_or_an_omitted_observable(
        self, monkeypatch: MonkeyPatch, fault: str
    ) -> None:
        # Given: a real decoded retained asset with one deliberately invalid typed projection
        decoder = decode_tolerance_asset

        def changed(
            payload: bytes, *, expected_byte_count: int, expected_sha256: str
        ) -> GraphPhaseToleranceAsset:
            asset = decoder(
                payload, expected_byte_count=expected_byte_count, expected_sha256=expected_sha256
            )
            if fault == "decision-id":
                return replace(asset, tolerance_decision_id="TOL-002")
            return replace(asset, comparisons=())

        monkeypatch.setattr(material, "decode_tolerance_asset", changed)
        locator = json.loads((_ROOT / "spec/canonical-reference-status.json").read_bytes())[
            "suite_manifest"
        ]
        suite = decode_suite_manifest(
            (
                answer_directory(_ROOT, "docs/evidence/goldens/v1")
                / locator["path"].removeprefix("docs/evidence/goldens/v1/")
            ).read_bytes(),
            expected_byte_count=locator["byte_count"],
            expected_sha256=locator["sha256"],
        )
        message = (
            "selftest graph fixture omits an observable tolerance site"
            if fault == "missing-site"
            else "selftest tolerance asset must bind its generation TOL-001"
        )

        # When: materialization derives declarations without executing or blessing any output
        # Then: the fixture is refused rather than silently dropping a required check
        with pytest.raises(CanonicalReferenceError, match=f"^{message}$"):
            material.route_templates(
                SuiteObjectWriter(generation_identity()),
                answer_directory(_ROOT, "docs/evidence/goldens/v1"),
                suite,
            )

    @pytest.mark.parametrize(
        ("phase", "site", "expected"),
        [
            ("forward", "prediction", "output_projection"),
            ("forward", "logits", "output_projection"),
            ("forward", "input_projection", "input_projection"),
            ("backward", "loss", "loss"),
            ("backward", "input_gradient", "input_projection.input_gradient"),
            (
                "backward",
                "final_normalization.normalization_scale",
                "final_normalization.scale_gradient",
            ),
            ("backward", "block.0.normalization_scale", "block.0.normalization.scale_gradient"),
            ("backward", "input_projection.weight", "input_projection.weight_gradient"),
            ("backward", "output_projection.bias", "output_projection.bias_gradient"),
        ],
        ids=(
            "prediction",
            "logits",
            "input-projection",
            "loss",
            "input-gradient",
            "final-scale-gradient",
            "block-scale-gradient",
            "input-weight-gradient",
            "output-bias-gradient",
        ),
    )
    def should_use_the_existing_phase_owner_for_observable_trace_names(
        self, phase: Literal["forward", "backward"], site: str, expected: str
    ) -> None:
        # Given: an existing persisted observable name and its owning graph phase
        # When: both fixture declarations and phase writers use the same projection
        observed = phase_comparison_id(site, phase=phase)

        # Then: no alternate alias grammar is introduced by the selftest materializer
        assert observed == expected

    def should_refuse_an_unrecognized_backward_store_name(self) -> None:
        # Given: a name with no parameter-gradient representation in GRAPH-001
        # When: the owned mapper receives it as a backward observable
        # Then: no invented trace identity is emitted
        with pytest.raises(
            CanonicalReferenceError, match=r"^parameter unknown has no GRAPH-001 gradient store$"
        ):
            phase_comparison_id("unknown", phase="backward")
