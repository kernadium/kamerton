"""Given/When/Then device tests for the small host values every Triton launch binds."""

from __future__ import annotations

import struct

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.launch_value_sources import LAUNCH_VALUE_SOURCES
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
)

pytestmark = pytest.mark.rocm


class WhenLaunchValuesAreBoundOnTheDevice:
    def should_bind_one_pack_with_exact_words_and_same_device_scalar_views(self) -> None:
        # Given: an executable anchor with no outstanding staged sources
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        torch_backend.synchronize_current_stream(anchor)
        values = (-0.0, 2.0**-149, 3.4028234663852886e38, 0.9, 1.0e-6)
        expected = tuple(struct.unpack("<I", struct.pack("<f", value))[0] for value in values)

        # When: one upload supplies all the unchanged scalar-pointer arguments
        scalars = torch_backend.bind_fp32_scalars(anchor, values)

        # Then: exactly one pinned source backs shared, correctly offset scalar views
        (source,) = LAUNCH_VALUE_SOURCES.owned(device)
        assert isinstance(source, torch.Tensor) and source.is_pinned()
        assert source.dtype is torch.float32 and tuple(source.shape) == (len(values),)
        assert all(scalar.device == device and scalar.dtype is torch.float32 for scalar in scalars)
        assert all(scalar.shape == () for scalar in scalars)
        assert [scalar.storage_offset() for scalar in scalars] == list(range(len(values)))
        assert len({scalar.untyped_storage().data_ptr() for scalar in scalars}) == 1
        assert (
            tuple(int(scalar.view(torch.int32).cpu().item()) & 0xFFFF_FFFF for scalar in scalars)
            == expected
        )
        torch_backend.synchronize_current_stream(anchor)
        assert LAUNCH_VALUE_SOURCES.owned(device) == ()

    def should_bind_the_exact_layout_integers_on_the_anchor_device(self) -> None:
        # Given: an executable device anchor and layout integers up to the largest int64
        anchor = require_gpu_anchor()
        values = (1, 2, 3, (1 << 63) - 1)

        # When: the integers are bound as launch metadata through the staged copy
        metadata = torch_backend.bind_index_metadata(anchor, values)

        # Then: the anchor's device holds exactly those int64 values
        assert metadata.device == torch_backend.logical_tensor(anchor).device
        assert metadata.dtype is torch.int64
        assert tuple(metadata.cpu().tolist()) == values

    def should_bind_cohort_activity_bytes_as_kernel_integers_on_the_anchor_device(self) -> None:
        # Given: an executable anchor with no outstanding staged sources
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        torch_backend.synchronize_current_stream(anchor)

        # When: one cohort activity is bound for a launch through the staged copy
        activity = torch_backend.bind_activity_flags(anchor, b"\x01\x00\x01\x01")

        # Then: the device holds the int64 values, from one pinned source owned until the stream
        # completes
        (source,) = LAUNCH_VALUE_SOURCES.owned(device)
        assert isinstance(source, torch.Tensor) and source.is_pinned()
        assert (activity.device, activity.dtype) == (device, torch.int64)
        assert activity.cpu().tolist() == [1, 0, 1, 1]
        torch_backend.synchronize_current_stream(anchor)
        assert LAUNCH_VALUE_SOURCES.owned(device) == ()

    @pytest.mark.parametrize(
        "value",
        (
            pytest.param(1.0e-6, id="epsilon"),
            pytest.param(0.9, id="first-beta"),
            pytest.param(-0.0, id="negative-zero"),
            pytest.param(3.4028234663852886e38, id="largest-finite"),
        ),
    )
    def should_bind_the_host_binary32_rounding_of_each_scalar(self, value: float) -> None:
        # Given: an executable device anchor and one launch scalar
        anchor = require_gpu_anchor()
        expected_word = struct.unpack("<I", struct.pack("<f", value))[0]

        # When: the scalar is bound for a launch through the staged copy
        scalar = torch_backend.bind_fp32_scalar(anchor, value)

        # Then: the device word is the host's binary32 rounding of the same value
        assert scalar.device == torch_backend.logical_tensor(anchor).device
        assert scalar.dtype is torch.float32
        assert int(scalar.view(torch.int32).cpu().item()) & 0xFFFF_FFFF == expected_word


class WhenStagedLaunchValueSourcesAreOwnedOnTheDevice:
    def should_keep_the_queued_pack_source_when_scalar_view_preparation_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an executable anchor and a view failure after the real async upload
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        torch_backend.synchronize_current_stream(anchor)

        def failed_select(_tensor: torch.Tensor, _dimension: int, _ordinal: int) -> torch.Tensor:
            raise RuntimeError("synthetic scalar view failure")

        # When: the device copy is queued but exposing its scalar pointer views refuses
        with monkeypatch.context() as patched:
            patched.setattr(torch.Tensor, "select", failed_select)
            with pytest.raises(RuntimeError, match="synthetic scalar view failure"):
                torch_backend.bind_fp32_scalars(anchor, (0.5, 0.75))

        # Then: its pinned source remains owned until completion is actually observed
        (source,) = LAUNCH_VALUE_SOURCES.owned(device)
        assert isinstance(source, torch.Tensor) and source.is_pinned()
        assert source.tolist() == [0.5, 0.75]
        torch_backend.synchronize_current_stream(anchor)
        assert LAUNCH_VALUE_SOURCES.owned(device) == ()

    def should_own_one_pinned_source_per_launch_until_the_stream_is_known_complete(self) -> None:
        # Given: an executable device anchor whose stream is complete, so it owns no source
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        torch_backend.synchronize_current_stream(anchor)

        # When: two launches bind their layout integers through the staged copy
        torch_backend.bind_index_metadata(anchor, (5, 6))
        torch_backend.bind_index_metadata(anchor, (7,))

        # Then: each launch's own pinned host source is owned, oldest first, with its values
        owned = LAUNCH_VALUE_SOURCES.owned(device)
        assert len(owned) == 2
        assert all(isinstance(source, torch.Tensor) and source.is_pinned() for source in owned)
        assert [source.tolist() for source in owned if isinstance(source, torch.Tensor)] == [
            [5, 6],
            [7],
        ]

    def should_release_the_owned_sources_when_the_publication_synchronize_completes(
        self,
    ) -> None:
        # Given: an executable device anchor with one launch's source staged and owned
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        torch_backend.bind_fp32_scalar(anchor, 0.5)
        assert LAUNCH_VALUE_SOURCES.owned(device) != ()

        # When: the publication synchronize completes the device's current stream
        torch_backend.synchronize_current_stream(anchor)

        # Then: every source that stream has read is released
        assert LAUNCH_VALUE_SOURCES.owned(device) == ()
