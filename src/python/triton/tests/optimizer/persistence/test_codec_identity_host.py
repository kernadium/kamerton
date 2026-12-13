"""Native python_triton pre-decode codec refusal with synthetic host storage, never GPU evidence."""

import json
from dataclasses import replace

import pytest
from kamerton_python_test_support.optimizer_codec import (
    contained_decode_tripwire,
    mismatched_q8_descriptor,
)

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer import OptimizerStateError, load_state, persistence_codec
from tests.optimizer.persistence.optimizer_persistence_test_support import _dump
from tests.optimizer.state.optimizer_state_test_support import FixedDeviceOperations


class WhenCheckpointCodecIdentityIsChecked:
    @pytest.mark.parametrize(
        ("variant", "expected"),
        [
            pytest.param(OptimizerVariant.ADAMW32, "fp32_moment_tensors_v1", id="fp32-codec"),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                "dynamic_blockwise_q8_moment_tensors_v1",
                id="q8-codec",
            ),
        ],
    )
    def should_load_only_the_current_identity_before_any_native_upload(
        self, variant: OptimizerVariant, expected: str
    ) -> None:
        # Given: a genuine current descriptor made through the native persistence path.
        configuration, parameters, _device, _state, dumped = _dump(variant)
        # When: the complete current control is loaded through a synthetic host upload port.
        device = FixedDeviceOperations()
        load_state(configuration, parameters, dumped.payloads, dumped.descriptor_identity, device)
        # Then: each variant carries its declared codec identity and loads cleanly.
        assert (
            json.loads(dumped.payloads.descriptor_bytes)["optimizer_state_compatibility"][
                "optimizer_state_codec_id"
            ]
            == expected
        )
        assert device.upload_requests

    def should_refuse_mismatched_codec_before_contained_decode_or_upload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: self-consistent mismatched-codec identity bytes, not malformed descriptor hashes.
        configuration, parameters, _device, _state, dumped = _dump(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT
        )
        descriptor, identity = mismatched_q8_descriptor(dumped.payloads.descriptor_bytes)
        payloads = replace(dumped.payloads, descriptor_bytes=descriptor)
        device = FixedDeviceOperations()
        monkeypatch.setattr(persistence_codec, "read_tensor_pack", contained_decode_tripwire)
        # When: the real loader authenticates the descriptor before touching state payloads.
        with pytest.raises(OptimizerStateError) as refused:
            load_state(configuration, parameters, payloads, identity, device)
        # Then: the codec identity fails first and no native upload occurs.
        assert refused.value.__cause__ is not None and "codec disagrees" in str(
            refused.value.__cause__
        )
        assert device.upload_requests == []
