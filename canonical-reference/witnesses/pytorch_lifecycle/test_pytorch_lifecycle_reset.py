"""Complete-slice reset, mixed Q8 blocks and input-authority atomicity controls."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from witnesses.pytorch_lifecycle import pytorch_lifecycle_codec as codec
from witnesses.pytorch_lifecycle.lifecycle_test_support import context, registry, reset_material
from witnesses.pytorch_lifecycle.pytorch_lifecycle_optimizer import apply_lifecycle_step
from witnesses.pytorch_lifecycle.pytorch_lifecycle_reset import reset_lifecycle_cohorts
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import fresh_state, parameter_cohorts

_SELECTED_OWNER = 129


@pytest.fixture(autouse=True)
def bounded_cpu_threads() -> None:
    torch.set_num_threads(1)


class WhenCompleteIntermediateCohortsResetAtomically:
    @pytest.mark.parametrize("hybrid", (False, True), ids=("fp32", "hybrid"))
    def should_replace_all_three_slices_zero_moments_reset_age_and_preserve_count(
        self, hybrid: bool
    ) -> None:
        # Given: nonzero state, exact reset-input bytes and one complete intermediate cohort
        configuration = context(hybrid=hybrid, width=64, intermediate=64)
        initial = fresh_state(configuration, registry(configuration, 2.0))
        warm = apply_lifecycle_step(configuration, initial, registry(configuration, -1.0)).state
        material = reset_material(configuration, (1,))

        # When: up/gate rows and the down column are replaced in one private transaction
        reset = reset_lifecycle_cohorts(configuration, warm, material)

        # Then: supplied weights are exact; zero logical resets decode with the q8-v2 prior.
        assert reset.selected_cohorts == (129,)
        assert reset.state.update_count == warm.update_count == 1
        assert reset.state.first_products.array()[129] == 1.0
        assert reset.state.second_products.array()[129] == 1.0
        peers = np.arange(configuration.cohort_count) != _SELECTED_OWNER
        assert (
            warm.first_products.array()[peers].tobytes()
            == reset.state.first_products.array()[peers].tobytes()
        )
        for before, after, first, second in zip(
            warm.parameters,
            reset.state.parameters,
            reset.state.first_moments,
            reset.state.second_moments,
            strict=True,
        ):
            selected = parameter_cohorts(configuration, before.name).numpy() == _SELECTED_OWNER
            assert before.array()[~selected].tobytes() == after.array()[~selected].tobytes()
            assert np.all(codec.decode_moment(first).numpy()[selected] == 0.0)
            if isinstance(second, codec.Q8Moment):
                indices = np.flatnonzero(selected)
                minimum = np.frombuffer((0x336C3924).to_bytes(4, "little"), dtype="<f4")[0]
                expected = (
                    second.scales.array()[indices // codec.BLOCK_SIZE].astype(np.float64)
                    * float(minimum)
                ).astype(np.float32)
                np.testing.assert_array_equal(
                    codec.decode_moment(second).numpy()[selected], expected
                )
            else:
                assert np.all(codec.decode_moment(second).numpy()[selected] == 0.0)
            for supplied in material.slices[0].records:
                if supplied.name == after.name:
                    actual = (
                        after.array()[:, 1]
                        if after.name.endswith("down_projection.weight")
                        else after.array()[1, :]
                    )
                    assert actual.tobytes() == supplied.payload
        assert reset.before_identity == warm.identity
        assert reset.event_identity != reset.input_identity
        if hybrid:
            first = reset.state.first_moments[2]
            assert isinstance(first, codec.Q8Moment)
            # Old decoded peer is (-0x3f7e3333)*0.5; reset forces complete-block re-encoding.
            assert first.scales.payload[:4] == (0x3EFE3333).to_bytes(4, "little")
            prior = warm.first_moments[2]
            assert isinstance(prior, codec.Q8Moment)
            assert first.codes.payload[256:] == prior.codes.payload[256:]
            assert first.scales.payload[4:] == prior.scales.payload[4:]

    def should_encode_each_intersecting_block_once_after_all_selected_resets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: two reset rows share an up/gate block; each down column crosses sixteen blocks
        configuration = context(hybrid=True, width=64, intermediate=64)
        warm = apply_lifecycle_step(
            configuration,
            fresh_state(configuration, registry(configuration, 2.0)),
            registry(configuration, -1.0),
        ).state
        material = reset_material(configuration, (1, 2))
        original = codec.encode_moment
        encoded_shapes: list[tuple[int, ...]] = []

        def count_encode(name: str, logical: torch.Tensor, *, second: bool) -> codec.Q8Moment:
            encoded_shapes.append(tuple(logical.shape))
            return original(name, logical, second=second)

        monkeypatch.setattr(codec, "encode_moment", count_encode)

        # When: all logical replacements precede complete-block encoding
        result = reset_lifecycle_cohorts(configuration, warm, material)

        # Then: two up/gate and sixteen down blocks, for two moments, encode exactly once
        assert encoded_shapes == [(256,)] * 36
        assert result.selected_cohorts == (129, 130)
        assert result.state.update_count == 1

    @pytest.mark.parametrize(
        "fault",
        ("digest", "partial", "duplicate", "authority", "initialization"),
        ids=("digest", "partial", "duplicate", "authority", "initialization"),
    )
    def should_refuse_bad_material_without_changing_any_original_bytes(self, fault: str) -> None:
        # Given: a complete immutable source with one adjacent reset input/authority defect
        configuration = context()
        state = fresh_state(configuration, registry(configuration, 2.0))
        material = reset_material(configuration, (1,))
        if fault == "digest":
            material = replace(material, expected_material_identity="0" * 64)
        elif fault == "partial":
            selection = material.slices[0]
            selection = replace(
                selection, down_column=replace(selection.down_column, name="omitted")
            )
            material = replace(material, slices=(selection,))
            material = replace(material, expected_material_identity=material.identity)
        elif fault == "duplicate":
            material = replace(material, slices=material.slices * 2)
            material = replace(material, expected_material_identity=material.identity)
        elif fault == "authority":
            material = replace(material, authority_identity="0" * 64)
        else:
            material = replace(material, initialization_identity="0" * 64)
        identity = state.identity

        # When: independent reset validates the exact input and complete cohort inventory
        # Then: no reset result escapes and every original payload is unchanged
        with pytest.raises(ValueError):
            reset_lifecycle_cohorts(configuration, state, material)
        assert state.identity == identity
