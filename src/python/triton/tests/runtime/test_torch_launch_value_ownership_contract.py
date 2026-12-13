"""Given/When/Then host contract: staged launch-value sources stay owned until streams finish.

The owner is framework-free; host tensors stand in for the pinned sources a GPU upload stages.
The GPU staging itself and its release by the publication synchronize are device evidence, in
test_torch_launch_value_upload_triton.py.
"""

from __future__ import annotations

import struct
import weakref

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.launch_value_sources import LaunchValueSources

_HOST = torch.device("cpu")
_OTHER = torch.device("meta")


class WhenLaunchValueSourcesAreOwned:
    def should_keep_the_first_source_owned_and_intact_while_a_second_launch_stages(self) -> None:
        # Given: an owner holding the first launch's staged source
        owner = LaunchValueSources()
        first_staged = torch.tensor((1, 2, 3), dtype=torch.int64)
        kept = owner.keep(_HOST, first_staged)

        # When: a second launch stages its values before the stream is known complete
        owner.keep(_HOST, torch.tensor((7, 8, 9), dtype=torch.int64))

        # Then: keep hands back the very source it owns, both sources are owned in separate
        # buffers, oldest first, and the first keeps its own values
        first, second = owner.owned(_HOST)
        assert kept is first_staged
        assert first is first_staged
        assert isinstance(first, torch.Tensor)
        assert isinstance(second, torch.Tensor)
        assert first.data_ptr() != second.data_ptr()
        assert first.tolist() == [1, 2, 3]
        assert second.tolist() == [7, 8, 9]

    def should_release_only_the_sources_of_the_completed_device(self) -> None:
        # Given: staged sources queued for two devices
        owner = LaunchValueSources()
        owner.keep(_HOST, torch.tensor((1,), dtype=torch.int64))
        owner.keep(_OTHER, torch.tensor(0.5, dtype=torch.float32))

        # When: the host device's stream is known complete
        owner.release(_HOST)

        # Then: that device's sources are released and the other device's stay owned
        assert owner.owned(_HOST) == ()
        assert len(owner.owned(_OTHER)) == 1

    def should_release_the_sources_when_a_control_flag_read_completes_the_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the backend's owner holding one staged source on the flag's device
        owner = LaunchValueSources()
        monkeypatch.setattr(torch_backend, "LAUNCH_VALUE_SOURCES", owner)
        owner.keep(_HOST, torch.tensor((4, 5), dtype=torch.int64))
        owned_before_read = len(owner.owned(_HOST))

        # When: a blocking control-flag read completes that device's stream
        value = torch_backend.read_control_flag(torch.zeros((), dtype=torch.int32))

        # Then: the flag value is read and the source owned until then is released
        assert (owned_before_read, value) == (1, 0)
        assert owner.owned(_HOST) == ()

    def should_keep_the_sources_when_the_publication_synchronize_refuses_a_host_view(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the backend's owner holding one staged source, and a host reference view
        owner = LaunchValueSources()
        monkeypatch.setattr(torch_backend, "LAUNCH_VALUE_SOURCES", owner)
        owner.keep(_HOST, torch.tensor((4, 5), dtype=torch.int64))
        reference = torch_backend.admit_contiguous_tensor(torch.zeros((2,)))

        # When: the publication synchronize refuses because no GPU stream was completed
        with pytest.raises(RuntimeError, match="device completion requires an executable GPU"):
            torch_backend.synchronize_current_stream(reference)

        # Then: nothing is known complete, so the source stays owned
        assert len(owner.owned(_HOST)) == 1


class WhenLaunchValuesAreBoundForAHostView:
    def should_upload_one_pack_and_keep_exact_scalar_views_alive_across_another_binding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: finite values spanning signed zero, subnormals, endpoints and rounding
        anchor = torch_backend.admit_contiguous_tensor(torch.zeros((2,)))
        values = (
            0.0,
            -0.0,
            2.0**-149,
            -(2.0**-149),
            3.4028234663852886e38,
            -3.4028234663852886e38,
            0.9,
            1.0e-6,
        )
        expected = tuple(struct.unpack("<I", struct.pack("<f", value))[0] for value in values)
        bindings: list[tuple[object, torch.Tensor]] = []
        bind_values = torch_backend._bind_launch_values

        def observed_values(
            device: torch.device, source: object, dtype: torch.dtype
        ) -> torch.Tensor:
            packed = bind_values(device, source, dtype)
            bindings.append((source, packed))
            return packed

        monkeypatch.setattr(torch_backend, "_bind_launch_values", observed_values)

        # When: a single pack creates scalar views and a later call binds fresh storage
        scalars = torch_backend.bind_fp32_scalars(anchor, values)
        assert len(bindings) == 1 and bindings[0][0] is values
        packed = bindings[0][1]
        storage_address = packed.untyped_storage().data_ptr()
        retained_pack = weakref.ref(packed)
        bindings.clear()
        del packed
        next_scalars = torch_backend.bind_fp32_scalars(anchor, values)

        # Then: scalar views alone retain the original pack, with exact ordered words
        assert retained_pack() is not None and len(bindings) == 1
        assert all(scalar.shape == () and scalar.dtype is torch.float32 for scalar in scalars)
        assert all(scalar.device == _HOST for scalar in scalars)
        assert [scalar.storage_offset() for scalar in scalars] == list(range(len(values)))
        assert all(scalar.untyped_storage().data_ptr() == storage_address for scalar in scalars)
        assert tuple(int(scalar.view(torch.int32).item()) & 0xFFFF_FFFF for scalar in scalars) == (
            expected
        )
        assert next_scalars[0].untyped_storage().data_ptr() != storage_address

    def should_bind_cohort_activity_bytes_as_kernel_integers_on_the_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the backend's owner, empty, and a host view anchoring the launch
        owner = LaunchValueSources()
        monkeypatch.setattr(torch_backend, "LAUNCH_VALUE_SOURCES", owner)
        anchor = torch_backend.admit_contiguous_tensor(torch.zeros((2,)))

        # When: one cohort activity is bound for a launch
        activity = torch_backend.bind_activity_flags(anchor, b"\x01\x00\x01")

        # Then: the host holds the int64 values the kernels read, and no source is owned
        assert (activity.device, activity.dtype) == (_HOST, torch.int64)
        assert activity.tolist() == [1, 0, 1]
        assert owner.owned(_HOST) == ()

    def should_bind_the_exact_values_on_the_host_without_staging_a_source(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the backend's owner, empty, and a host view anchoring the launch
        owner = LaunchValueSources()
        monkeypatch.setattr(torch_backend, "LAUNCH_VALUE_SOURCES", owner)
        anchor = torch_backend.admit_contiguous_tensor(torch.zeros((2,)))

        # When: layout integers and one binary32 scalar are bound for a launch
        metadata = torch_backend.bind_index_metadata(anchor, (3, (1 << 63) - 1))
        scalar = torch_backend.bind_fp32_scalar(anchor, 0.5)

        # Then: the plain host construction holds the exact values and no source is owned,
        # because a host copy completes before the call returns
        assert (metadata.device, metadata.dtype) == (_HOST, torch.int64)
        assert metadata.tolist() == [3, (1 << 63) - 1]
        assert (scalar.device, scalar.dtype, scalar.item()) == (_HOST, torch.float32, 0.5)
        assert owner.owned(_HOST) == ()
