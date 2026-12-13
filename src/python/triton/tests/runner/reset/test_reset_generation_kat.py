"""Given/When/Then KAT: Triton's post-reset parameter generation follows PROTOCOL-001 exactly.

The expected value is computed here from the decision text alone: the retained root and slice
field lists, the stated value representations, the post_parameter_generation_id key omitted
entirely, RFC 8785, Triton's documented domain prefix and SHA-256. It never calls Triton's or
canonical's derivation. Canonical ``bind_neuron_reset_event_generation`` implements the same rule
under its own prefix and is used only as a test oracle for the formula, never for the value.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any, Final, cast

import pytest
import rfc8785
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEvent,
    NeuronResetEventSlice,
    bind_neuron_reset_event_generation,
    encode_neuron_reset_event,
)

from kamerton_triton.optimizer.reset_records import (
    POST_RESET_GENERATION_DOMAIN,
    derive_post_generation,
    post_generation_projection,
)
from tests.architecture.canonical_closure_test_support import REPOSITORY_ROOT

_DECISIONS: Final = REPOSITORY_ROOT / "spec/decisions"
_RULE: Final = json.loads((_DECISIONS / "PROTOCOL-001.json").read_bytes())["normative_value"][
    "neuron_reset_event_output"
]
_POST_KEY: Final = "post_parameter_generation_id"
_VERSIONS: Final = json.loads((REPOSITORY_ROOT / "spec/assets/consumed-versions.json").read_bytes())
# Triton's documented prefix, restated here as the KAT's own constant.
_PYTHON_TRITON_PREFIX: Final = b"kamerton.python_triton.reset-generation/v1\x00"
_CANONICAL_PREFIX: Final = b"kamerton.canonical.reset-generation/v1\x00"


def _slice(
    block: int, index: int, cohort: int, generation: int, seed: str
) -> NeuronResetEventSlice:
    return NeuronResetEventSlice(
        block_number=block,
        intermediate_index=index,
        update_cohort_ordinal=cohort,
        neuron_reset_generation=generation,
        up_projection_row_sha256=(seed + "1") * 32,
        gate_projection_row_sha256=(seed + "2") * 32,
        down_projection_column_sha256=(seed + "3") * 32,
    )


def _event(
    policy: str | None, variant: str, slices: tuple[NeuronResetEventSlice, ...]
) -> NeuronResetEvent:
    return NeuronResetEvent(
        action_identity_sha256="a1" * 32,
        initialization_event_identity_sha256="b2" * 32,
        policy_identity_sha256=policy,
        parameter_seed="0x0123456789abcdef",
        optimizer_variant=cast(Any, variant),
        selected_slices=slices,
        pre_parameter_generation_id="c3" * 32,
        post_parameter_generation_id="0" * 64,
        pre_neuron_reset_generation_ledger_sha256="d4" * 32,
        post_neuron_reset_generation_ledger_sha256="e5" * 32,
    )


def _decision_projection(event: NeuronResetEvent) -> dict[str, object]:
    """Build the projection from the decision's field lists and value representations only."""

    root = {
        "action_identity_sha256": event.action_identity_sha256,
        **{
            category: {
                name: _VERSIONS[category][name] for name in _RULE["consumed_version_keys"][category]
            }
            for category in ("spec_versions", "file_format_versions", "protocol_versions")
        },
        "initialization_event_identity_sha256": event.initialization_event_identity_sha256,
        "optimizer_variant": str(event.optimizer_variant),
        "parameter_seed": event.parameter_seed,
        "policy_identity_sha256": event.policy_identity_sha256,
        "post_neuron_reset_generation_ledger_sha256": (
            event.post_neuron_reset_generation_ledger_sha256
        ),
        "pre_parameter_generation_id": event.pre_parameter_generation_id,
        "pre_neuron_reset_generation_ledger_sha256": (
            event.pre_neuron_reset_generation_ledger_sha256
        ),
        "schema": _RULE["body_schema"],
        "selected_slices": [
            {
                "block_number": str(value.block_number),
                "intermediate_index": str(value.intermediate_index),
                "neuron_reset_generation": value.neuron_reset_generation,
                "reset_slice_sha256": {
                    "down_projection_column": value.down_projection_column_sha256,
                    "gate_projection_row": value.gate_projection_row_sha256,
                    "up_projection_row": value.up_projection_row_sha256,
                },
                "update_cohort_ordinal": str(value.update_cohort_ordinal),
            }
            for value in event.selected_slices
        ],
    }
    assert set(root) == set(_RULE["root_fields"]) - {_POST_KEY}
    assert all(
        set(cast(dict[str, object], item)) == set(_RULE["selected_slice_fields"])
        for item in cast(list[object], root["selected_slices"])
    )
    return root


def _expected(event: NeuronResetEvent) -> str:
    projection = rfc8785.dumps(cast(Any, _decision_projection(event)))
    return hashlib.sha256(_PYTHON_TRITON_PREFIX + projection).hexdigest()


class WhenTheDecisionRuleIsRead:
    def should_state_the_omitted_key_projection_and_engine_prefix_rule(self) -> None:
        # Given: the retained PROTOCOL-001 neuron_reset_event_output rule text
        rule = _RULE["rule"]

        # When: the clauses the recomputation relies on are looked up in it
        clauses = (
            "post_parameter_generation_id key omitted entirely, not encoded as null",
            "RFC 8785 encodes that acyclic projection",
            "reset-generation domain prefix before those canonical bytes",
        )
        missing = [clause for clause in clauses if clause not in rule]

        # Then: it still defines the formula recomputed here; python_triton documents its prefix
        assert missing == []
        assert "post_parameter_generation_id key omitted entirely, not encoded as null" in rule
        assert "RFC 8785 encodes that acyclic projection" in rule
        assert "reset-generation domain prefix before those canonical bytes" in rule
        assert POST_RESET_GENERATION_DOMAIN == _PYTHON_TRITON_PREFIX


_FOR_EACH_EVENT = pytest.mark.parametrize(
    "event",
    [
        pytest.param(
            _event(None, "adamw32", (_slice(0, 1, 5, 1, "4"),)), id="one_slice_null_policy"
        ),
        pytest.param(
            _event(
                "f6" * 32,
                "hybrid_blockwise_adamw8bit",
                (_slice(0, 0, 4, 1, "5"), _slice(2, 6, 38, 30_023_997, "6")),
            ),
            id="two_slices_policy_maximum_generation",
        ),
    ],
)


class WhenAnEventGenerationIsDerived:
    @_FOR_EACH_EVENT
    def should_equal_the_decision_formula_when_computed_independently(
        self, event: NeuronResetEvent
    ) -> None:
        # Given: one unbound event and the value recomputed from the decision text only
        expected = _expected(event)

        # When: python_triton derives its post-reset parameter generation
        derived = derive_post_generation(event)

        # Then: the values are identical and the complete event is that projection plus the key
        bound = replace(event, post_parameter_generation_id=derived)
        assert derived == expected
        assert json.loads(encode_neuron_reset_event(bound)) == {
            **_decision_projection(event),
            _POST_KEY: derived,
        }

    @_FOR_EACH_EVENT
    def should_follow_the_same_formula_as_the_canonical_oracle_under_its_own_prefix(
        self, event: NeuronResetEvent
    ) -> None:
        # Given: canonical's derivation of the same rule, used for the formula only
        oracle = bind_neuron_reset_event_generation(event).post_parameter_generation_id

        # When: python_triton's projection bytes are hashed under the canonical prefix instead
        projection = post_generation_projection(event)

        # Then: the projections agree, while the engine-specific values differ by prefix
        assert hashlib.sha256(_CANONICAL_PREFIX + projection).hexdigest() == oracle
        assert derive_post_generation(event) != oracle

    @_FOR_EACH_EVENT
    def should_differ_from_a_projection_that_encodes_the_post_key_as_null(
        self, event: NeuronResetEvent
    ) -> None:
        # Given: the forbidden variant, the post key kept but encoded as null
        with_null = {**_decision_projection(event), _POST_KEY: None}

        # When: that variant is hashed under the same prefix
        forbidden = hashlib.sha256(
            _PYTHON_TRITON_PREFIX + rfc8785.dumps(cast(Any, with_null))
        ).hexdigest()

        # Then: the decision's omission rule is discriminating
        assert derive_post_generation(event) != forbidden
