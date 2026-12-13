"""Reauthenticated corrupt Muon payloads still fail semantic/atomic state admission."""

import hashlib
from copy import replace
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.optimizer.muon.blocks import is_muon_parameter
from kamerton_canonical.optimizer.muon.codec import encode_muon_momentum
from kamerton_canonical.optimizer.muon.payload import MuonHybridPayload
from kamerton_canonical.optimizer.muon.storage import (
    authenticate_muon_payload,
    store_muon_payload,
)
from kamerton_canonical.optimizer.ports import OptimizerError, optimizer_parameter_specifications
from kamerton_canonical.optimizer.state_persistence.state_codec import dump_state, load_state
from tests.muon.support import muon_configuration, q8_state_record_fixture, state_bytes
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    graph,
    parameters,
    with_state_records,
)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("reserved-code", id="reserved255"),
        pytest.param("no-endpoint", id="positive-scale-no-endpoint"),
        pytest.param("negative-zero-scale", id="negative-zero-scale"),
        pytest.param("age-product", id="muon-age-not-one"),
        pytest.param("inventory", id="missing-record"),
    ],
)
def test_should_reject_corrupt_state_when_outer_hashes_are_authentic(mutation: str) -> None:
    # Given: A real complete q8 state, then malformed native bytes with recomputed outer identities.
    fixture = q8_state_record_fixture()
    records = list(fixture.decoded_records)
    if mutation == "inventory":
        records.pop(0)
    else:
        suffix = ".moment_code" if mutation == "reserved-code" else ".moment_scale"
        if mutation == "age-product":
            index = next(
                number
                for number, record in enumerate(records)
                if record.name == "optimizer_state.first_beta_product"
            )
            words = np.frombuffer(records[index].payload, dtype="<f4").copy()
            # GRAPH-001: first intermediate cohort follows the input and block-gain cohorts.
            words[2 * fixture.model.model_width] = np.float32(0.5)
        else:
            index = next(
                number for number, record in enumerate(records) if record.name.endswith(suffix)
            )
            dtype = np.uint8 if mutation == "reserved-code" else np.float32
            words = np.frombuffer(records[index].payload, dtype=dtype).copy()
            words[0] = (
                255
                if mutation == "reserved-code"
                else (-0.0 if mutation == "negative-zero-scale" else 1.0)
            )
        records[index] = replace(records[index], payload=words.tobytes())
    bad = with_state_records(fixture.payloads, tuple(records))
    # When: The ordinary loader authenticates outer hashes and reaches native semantic validation.
    with pytest.raises(ValueError):
        load_state(
            bindings=fixture.bindings,
            payloads=bad,
            descriptor_byte_count=len(bad.descriptor_bytes),
            descriptor_sha256=hashlib.sha256(bad.descriptor_bytes).hexdigest(),
        )
    # Then: No partial state is returned and the original source remains intact and usable.
    assert state_bytes(fixture.model, fixture.candidate.optimizer_state) == (
        fixture.before_state_bytes
    )
    assert dump_state(bindings=fixture.bindings, candidate=fixture.candidate) == fixture.payloads


def test_should_refuse_before_publishing_state_when_live_momentum_mismatches() -> None:
    # Given: Individually valid live configuration and projection that disagree on momentum.
    model = graph("adamw32")
    optimizer = muon_configuration("muon_hybrid32")
    values = parameters(model)
    original = candidate(model, optimizer, values)
    live = bindings(model, optimizer, values)
    inconsistent = replace(
        live,
        optimizer_state_compatibility=replace(live.optimizer_state_compatibility, momentum=0.25),
    )
    # When: The actual persistence facade authenticates both live authorities together.
    with pytest.raises(ValueError, match="momentum disagrees"):
        dump_state(bindings=inconsistent, candidate=original)
    # Then: The independently matching original still publishes a valid complete descriptor.
    assert dump_state(bindings=live, candidate=original).descriptor_bytes


@pytest.mark.parametrize(
    ("case", "pattern"),
    (
        pytest.param("auth-bad-variant", "exact Muon optimizer variant", id="auth-bad-variant"),
        pytest.param("store-bad-variant", "exact Muon optimizer variant", id="store-bad-variant"),
        pytest.param("wrong-payload-type", "exact MuonHybridPayload", id="wrong-payload-type"),
        pytest.param("incomplete-payload", "complete record", id="incomplete-payload"),
        pytest.param("non-ndarray-moment", "fp32 tensor storage", id="non-ndarray-moment"),
        pytest.param("negative-second", "second_moment must be nonnegative", id="negative-second"),
        pytest.param("role-shape-mismatch", "role or shape disagrees", id="role-shape-mismatch"),
    ),
)
def test_should_refuse_malformed_muon_storage_payloads_when_authenticated_or_stored(
    case: str, pattern: str
) -> None:
    # Given: a real small model parameter plan and valid baseline Muon hybrid payload mappings.
    model = graph("adamw32")
    plan = plan_parameter_shapes(model)
    specs = optimizer_parameter_specifications(plan)
    matrices = tuple(spec for spec in specs if is_muon_parameter(spec))
    remainder = tuple(spec for spec in specs if not is_muon_parameter(spec))
    logical_first = {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in specs}
    logical_second = {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in remainder}
    valid_q8 = store_muon_payload(
        plan, "muon_hybrid_blockwise8bit", (logical_first, logical_second)
    )
    # When: Muon storage authentication or encoding receives one contract-breaking input.
    with pytest.raises(OptimizerError, match=pattern):
        # Then: malformed variant, payload type, moment dtype/sign, or shape fails closed.
        if case == "auth-bad-variant":
            authenticate_muon_payload(plan, "adamw32", valid_q8)
        elif case == "store-bad-variant":
            store_muon_payload(plan, "adamw32", (logical_first, logical_second))
        elif case == "wrong-payload-type":
            authenticate_muon_payload(plan, "muon_hybrid32", cast(Any, object()))
        elif case == "incomplete-payload":
            authenticate_muon_payload(plan, "muon_hybrid32", object.__new__(MuonHybridPayload))
        elif case == "non-ndarray-moment":
            bad_first = {**logical_first, remainder[0].name: cast(Any, [0.0])}
            store_muon_payload(plan, "muon_hybrid32", (bad_first, logical_second))
        elif case == "negative-second":
            bad_second = {
                **logical_second,
                remainder[0].name: np.full(remainder[0].shape, -1.0, dtype=np.float32),
            }
            store_muon_payload(plan, "muon_hybrid32", (logical_first, bad_second))
        else:
            wrong_encoded = encode_muon_momentum(
                np.zeros((1, 2), dtype=np.float32), "block_up_projection_weight"
            )
            bad_momentum = {**dict(valid_q8.muon_momentum), matrices[0].name: wrong_encoded}
            bad_payload = MuonHybridPayload(
                muon_momentum=bad_momentum,
                first_moment=valid_q8.first_moment,
                second_moment=valid_q8.second_moment,
            )
            authenticate_muon_payload(plan, "muon_hybrid_blockwise8bit", bad_payload)
