"""Closed shared-rate configuration and variant-specific materialization controls."""

import hashlib
import json
from copy import replace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    ConfigurationError,
    OptimizerConfigurationError,
    OptimizerVariant,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from tests.muon.support import muon_configuration
from tests.optimizer_state.optimizer_state_codec_support import (
    configuration_record,
    graph,
    optimizer,
)


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_require_only_six_flat_scalars_when_muon_configuration_roundtrips(
    variant: OptimizerVariant,
) -> None:
    # Given: Explicit Muon values beside the required empty payload.
    record = configuration_record(graph("adamw32"), muon_configuration(variant))
    # When: The actual configuration owner serializes and authenticates its canonical bytes.
    payload = serialize_configuration(record)
    parsed = validate_configuration(
        parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
    )
    # Then: Exactly the specified flat fields survive, with no two-rate alias or nested defaults.
    assert parsed == record
    assert set(json.loads(payload)["optimizer_configuration"]) == {
        "optimizer_variant",
        "learning_rate",
        "momentum",
        "beta_one",
        "beta_two",
        "optimizer_epsilon",
        "weight_decay",
        "variant_payload",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("momentum", None, id="null-momentum"),
        pytest.param("momentum", -0.0, id="negative-zero-momentum"),
        pytest.param("momentum", 1.0, id="momentum-one"),
        pytest.param("momentum", float("nan"), id="nonfinite-momentum"),
        pytest.param("learning_rate", 0.0, id="zero-rate"),
        pytest.param("learning_rate", 8.0, id="decay-product-one"),
    ],
)
def test_should_refuse_without_changing_source_when_required_scalar_is_invalid(
    field: str, value: object
) -> None:
    # Given: One valid immutable Muon configuration and an adjacent invalid scalar.
    original = muon_configuration("muon_hybrid32")
    before = original.momentum, original.learning_rate
    # When: The ordinary constructor/replace boundary rematerializes the supplied value.
    with pytest.raises(OptimizerConfigurationError):
        replace(original, **{field: cast(Any, value)})
    # Then: Its valid source values remain unchanged.
    assert (original.momentum, original.learning_rate) == before


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing-momentum", id="missing"),
        pytest.param("muon_learning_rate", id="old-muon-rate"),
        pytest.param("adamw_learning_rate", id="old-adamw-rate"),
        pytest.param("variant_payload", id="nonempty-payload"),
    ],
)
def test_should_reject_closed_record_when_fields_are_missing_or_obsolete(mutation: str) -> None:
    # Given: An authenticated-format configuration with one closed-field mutation.
    source = serialize_configuration(
        configuration_record(graph("adamw32"), muon_configuration("muon_hybrid32"))
    )
    document = json.loads(source)
    fields = document["optimizer_configuration"]
    if mutation == "missing-momentum":
        fields.pop("momentum")
    elif mutation == "variant_payload":
        fields["variant_payload"] = {"momentum": 0.5}
    else:
        fields[mutation] = 0.03125
    payload = rfc8785.dumps(document)
    # When: Byte authentication succeeds but the actual variant's field closure is validated.
    with pytest.raises(ConfigurationError):
        validate_configuration(
            parse_configuration(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    # Then: The source record still roundtrips with exactly one shared rate.
    assert (
        serialize_configuration(
            configuration_record(graph("adamw32"), muon_configuration("muon_hybrid32"))
        )
        == source
    )


def test_should_keep_adamw_wire_fields_unchanged_when_muon_support_is_present() -> None:
    # Given: The existing explicit AdamW configuration with no momentum.
    record = configuration_record(graph("adamw32"), optimizer("adamw32"))
    # When: Existing serialization is used unchanged.
    fields = json.loads(serialize_configuration(record))["optimizer_configuration"]
    # Then: Momentum is neither serialized nor accepted as an unused AdamW field.
    assert set(fields) == {
        "optimizer_variant",
        "learning_rate",
        "beta_one",
        "beta_two",
        "optimizer_epsilon",
        "weight_decay",
        "variant_payload",
    }
    with pytest.raises(OptimizerConfigurationError, match="not a field"):
        replace(optimizer("adamw32"), momentum=0.5)
