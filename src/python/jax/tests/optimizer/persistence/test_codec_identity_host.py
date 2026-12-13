"""python_jax host checkpoint identity controls; no JAX SDK/device compilation."""

import importlib
import sys
from collections.abc import Iterator
from dataclasses import replace
from typing import Never, cast

import pytest
from kamerton_python_shared.optimizer.checkpoint.records import decode_persisted_descriptor
from kamerton_python_test_support.optimizer_codec import (
    contained_decode_tripwire,
    mismatched_q8_descriptor,
)

from kamerton_jax.optimizer import OptimizerStateError, persistence_codec
from kamerton_jax.optimizer.state_identity import OptimizerStateIdentity, state_identity
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.state.optimizer_state_test_support import checkpoint_configuration


@pytest.fixture(autouse=True)
def refuse_device_execution(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Use the real SDK only for types; refuse backend/plugin/device execution."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "")
    sdk = importlib.import_module("jax")
    bridge = importlib.import_module("jax._src.xla_bridge")
    before = tuple(bridge._backends)

    def forbidden(*_arguments: object, **_keywords: object) -> Never:
        raise AssertionError("HOST codec admission attempted backend/plugin/device execution")

    for name in ("devices", "local_devices", "device_put", "device_get", "jit"):
        monkeypatch.setattr(sdk, name, forbidden)
    for name in ("get_backend", "backends", "_init_backend", "register_plugin"):
        monkeypatch.setattr(bridge, name, forbidden)
    print(
        "HOST SDK import identity:",
        sdk.__version__,
        sdk.__file__,
        "preexisting backend keys:",
        before,
        "plugin modules:",
        sorted(name for name in sys.modules if name.startswith("jax_plugins.")),
    )
    yield
    assert tuple(bridge._backends) == before, "HOST descriptor checks initialized a backend"


class WhenCheckpointCodecIdentityIsChecked:
    @pytest.mark.parametrize(
        ("variant", "expected"),
        [
            pytest.param("adamw32", "fp32_moment_tensors_v1", id="fp32-codec"),
            pytest.param(
                "hybrid_blockwise_adamw8bit",
                "dynamic_blockwise_q8_moment_tensors_v1",
                id="q8-codec",
            ),
        ],
    )
    def should_admit_the_current_descriptor_through_the_native_identity_owner(
        self, variant: str, expected: str
    ) -> None:
        # Given: a complete authenticated current artifact from the existing host fixture.
        configuration = checkpoint_configuration(variant)
        fixture = optimizer_artifact(configuration, "17" * 32)
        # When: the exact shared doorway used by JAX constructs its native identity.
        _descriptor, identity = decode_persisted_descriptor(
            fixture.payloads.descriptor_bytes, fixture.descriptor_identity, OptimizerStateIdentity
        )
        # Then: each variant resolves its declared codec identity; no upload proof is claimed.
        assert identity.compatibility.optimizer_state_codec_id == expected
        assert identity == state_identity(configuration)

    def should_reject_mismatched_codec_before_state_decode_or_upload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: self-consistent mismatched-codec descriptor hashes around valid state bytes.
        configuration = checkpoint_configuration("hybrid_blockwise_adamw8bit")
        fixture = optimizer_artifact(configuration, "17" * 32)
        descriptor, identity = mismatched_q8_descriptor(fixture.payloads.descriptor_bytes)
        payloads = replace(fixture.payloads, descriptor_bytes=descriptor)
        monkeypatch.setattr(persistence_codec, "read_tensor_pack", contained_decode_tripwire)
        # When: the native decoder receives an unusable context: codec mismatch fails first.
        with pytest.raises(OptimizerStateError) as refused:
            persistence_codec.decode_payloads(
                cast(persistence_codec.PersistenceContext, object()), payloads, identity
            )
        # Then: codec incompatibility, not a context/device error, precedes contained decode.
        assert refused.value.__cause__ is not None and "codec disagrees" in str(
            refused.value.__cause__
        )
