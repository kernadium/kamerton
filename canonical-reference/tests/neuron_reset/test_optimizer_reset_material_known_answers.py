"""Frozen provider identities and independent mixed-block reset known answers."""

from copy import replace

import numpy as np
import pytest

from tests.neuron_reset.test_optimizer_reset_material_boundary import (
    _SECOND_ACTION_IDENTITY,
    _Context,
    _context,
    _execute,
    _fingerprints,
    _provider,
    _request,
)
from tests.optimizer_update.test_optimizer_hybrid_known_answers import _encoding, _payload


class WhenTheResetMaterialBoundaryReplacesDirectInitializationImports:
    def should_preserve_parameter_state_bytes_with_transaction_lineage_metadata(
        self,
    ) -> None:
        # Given: fixed original-seed AdamW generation-one, repeated, and hybrid-q8 transactions
        adam_context = _context(applied=True)
        adam_graph = adam_context[0]
        first = _execute(
            adam_context,
            _request(adam_context),
            _provider(adam_graph, adam_context[1]),
        )
        repeated_context: _Context = (
            adam_context[0],
            adam_context[1],
            first.parameter_registry,
            first.optimizer_state,
            first.neuron_reset_generation_ledger_payload,
            first.neuron_reset_generation_ledger_sha256,
        )
        second = _execute(
            repeated_context,
            _request(repeated_context, action_identity=_SECOND_ACTION_IDENTITY),
            _provider(adam_graph, repeated_context[1]),
        )
        hybrid_context = _context(q8=True)
        hybrid_graph = hybrid_context[0]
        hybrid = _execute(
            hybrid_context,
            _request(hybrid_context, selected_coordinates=((0, 1), (0, 2))),
            _provider(hybrid_graph, hybrid_context[1]),
        )

        # When: original-seed TensorPack and current ordinary-lineage identities are observed
        observed = (
            _fingerprints(adam_graph, first),
            _fingerprints(adam_graph, second),
            _fingerprints(hybrid_graph, hybrid),
        )

        # Then: parameter/state/ledger KATs stay exact; generation/event KATs bind transactions
        assert observed == (
            (
                "64cf54fb837f310d9aef0cf424f9d5375317c57d6051294cf8172a2d8bc0cda5",
                "30ebd39992ced5554327825b1a57a85da1e7eb7c5e57266d29b3cc416d00e8f0",
                "c7c58128244f346d8d3b90fc375afa82c4375f1676cecdc3c6032be7b9c4e5e7",
                "d10f47627b813723deef6de31203fe937751ce309f25f27943cc144c3459e91b",
                "9bc08709f518a32e694a16d3deb13633441de525b27dbfdc0acdfac90d4d7747",
            ),
            (
                "024f30b28e713cf20b20b1503e1e8e397e07a068fcb8f3a47e194ae8f821ed07",
                "30ebd39992ced5554327825b1a57a85da1e7eb7c5e57266d29b3cc416d00e8f0",
                "3d18c9e349efca5bbd852e14118730284d66c8db7f024037887c881d782ad16e",
                "711dba4c2fd92579fa02382c811cb9dde45ab2b12c6435b601025be12fe2fd24",
                "52033f611c02f5f7803a5cc2b509065269e4083e667cef2c0f259458e7a7f4de",
            ),
            (
                "b92d69702f8208b276c57aae89703893db70ad284ca2735b1f4bf563ade3bedb",
                "9149ebbac1c18f07ac6519d4db8f9cb822f3f3faa60badf0d6e79dcada8013c1",
                "1b9d97719eef05a06b367992f38448eb4ffb72df17d975d525a0794de65ea066",
                "634e24c844f4970bbb2faccd4db147803d75f4755b4cad9bc7aa9f160f6ae5c4",
                "616f8b2f79a70a9a6298419e15739ab8cd13bdf458308dca4aa3233e21540301",
            ),
        )


def _warm_mixed_reset_context(parameter_name: str, *, column: bool) -> _Context:
    context = _context(q8=True)
    state = context[3]
    payload = _payload(state)
    first, second = dict(payload.first_moment), dict(payload.second_moment)
    block_count = 16 if column else 1
    for entries, peer_code in ((first, 219), (second, 183)):
        prior = _encoding(entries[parameter_name])
        codes, scales = prior.moment_code.copy(), prior.moment_scale.copy()
        codes[: block_count * 4] = np.uint8(peer_code)
        if entries is first:
            codes[3 : block_count * 4 : 4] = np.uint8(35)
        if column:
            codes[:, 1] = np.uint8(255)
        else:
            codes[1] = np.uint8(255)
        scales[:block_count] = np.float32(2.0)
        entries[parameter_name] = replace(prior, moment_code=codes, moment_scale=scales)
    state = replace(
        state,
        payload=replace(payload, first_moment=first, second_moment=second),
        cohort_ages=replace(
            state.cohort_ages,
            first_beta_product=np.full_like(state.cohort_ages.first_beta_product, 0.5),
            second_beta_product=np.full_like(state.cohort_ages.second_beta_product, 0.25),
            update_count=1,
        ),
    )
    return (*context[:3], state, *context[4:])


class WhenNonzeroHybridMomentsShareResetBlocks:
    @pytest.mark.parametrize(
        ("parameter_name", "column"),
        (
            ("blocks.00000000.up_projection.weight", False),
            ("blocks.00000000.gate_projection.weight", False),
            ("blocks.00000000.down_projection.weight", True),
        ),
        ids=("up-row", "gate-row", "down-column"),
    )
    def should_match_independent_post_reset_codes_scales_and_products(
        self, parameter_name: str, column: bool
    ) -> None:
        # Given: selected entries are code 255 at scale two, with nonzero positive/negative peers.
        context = _warm_mixed_reset_context(parameter_name, column=column)
        graph, optimizer = context[:2]

        # When: intermediate cohort 129 resets row one of up/gate and column one of down.
        result = _execute(context, _request(context), _provider(graph, optimizer))

        # Then: protected signed +/-0x3f003333 and unsigned 0x3efe9999 table words times two
        # give exact peer maxima 0x3f803333/0x3f7e9999. Normalized peers are +/-1, not +/-1/2.
        # Signed -1 selects code 0; its stored decoded value need not equal the old peer.
        payload = _payload(result.optimizer_state)
        block_count = 16 if column else 1
        for entries, zero_code, scale_bits in (
            (payload.first_moment, 127, 0x3F80_3333),
            (payload.second_moment, 0, 0x3F7E_9999),
        ):
            expected_codes = np.full((64, 64), zero_code, dtype=np.uint8)
            expected_codes[: block_count * 4] = np.uint8(255)
            if entries is payload.first_moment:
                expected_codes[3 : block_count * 4 : 4] = np.uint8(0)
            if column:
                expected_codes[:, 1] = np.uint8(zero_code)
            else:
                expected_codes[1] = np.uint8(zero_code)
            expected_scale_bits = np.zeros(16, dtype=np.uint32)
            expected_scale_bits[:block_count] = np.uint32(scale_bits)
            actual = _encoding(entries[parameter_name])
            assert actual.moment_code.tobytes() == expected_codes.tobytes()
            assert actual.moment_scale.view(np.uint32).tobytes() == expected_scale_bits.tobytes()
        ages = result.optimizer_state.cohort_ages
        for actual_products, retained_product in (
            (ages.first_beta_product, 0.5),
            (ages.second_beta_product, 0.25),
        ):
            expected_products = np.full(257, retained_product, dtype=np.float32)
            expected_products[129] = np.float32(1.0)
            assert actual_products.tobytes() == expected_products.tobytes()
        assert ages.update_count == 1
