"""Authenticate every production q8 lookup word against the protected payload identities."""

import hashlib
import struct
from collections.abc import Callable
from itertools import pairwise
from typing import cast

import numpy as np
import pytest
import torch
from kamerton_canonical.optimizer.state_persistence import codec as canonical_codec

from kamerton_triton._internal import optimizer_step_adapter, torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton._internal.optimizer_device_adapter import OptimizerCodebookStorage
from kamerton_triton._internal.optimizer_reset_adapter import _load_program_modules
from kamerton_triton._internal.optimizer_step_adapter import TorchOptimizerStepDeviceOperations
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.optimizer.device_program.codebook_data import (
    SIGNED_CODEBOOK_BYTES,
    SIGNED_CODEBOOK_SHA256,
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_BYTES,
    UNSIGNED_CODEBOOK_SHA256,
    UNSIGNED_CODEBOOK_WORDS,
)
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from tests.optimizer.optimizer_program_adapter_test_support import (
    FakeProgramModule,
    hybrid_request,
    install_program_boundary,
)
from tests.optimizer.optimizer_q8_test_support import normalized_codebook_inputs
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor


def _host_anchor() -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))


class WhenCodebookStorageIsOwned:
    def should_publish_only_completed_tables_when_pending_requests_overlap(self) -> None:
        # Given: Actual CPU storage exercises ownership only, not GPU execution.
        owner, anchor = OptimizerCodebookStorage(), _host_anchor()
        first = owner.acquire(anchor)
        second = owner.acquire(anchor)
        # When: Only the first invocation reaches its completed-receipt boundary.
        owner.completed(anchor, first)
        reused = owner.acquire(anchor)
        # Then: Pending pairs were separate and only the completed pair is reused.
        assert first is not second
        assert reused is first
        assert bytes(torch_backend.logical_tensor(first.signed_view).view(torch.uint8).numpy()) == (
            SIGNED_CODEBOOK_BYTES
        )
        assert bytes(
            torch_backend.logical_tensor(first.unsigned_view).view(torch.uint8).numpy()
        ) == (UNSIGNED_CODEBOOK_BYTES)

    def should_register_reused_tables_without_upload_when_ready_storage_is_requested(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: A completed private pair and a recorded allocator-stream boundary.
        owner, anchor = OptimizerCodebookStorage(), _host_anchor()
        tables = owner.acquire(anchor)
        owner.completed(anchor, tables)
        recorded: list[TensorView] = []
        monkeypatch.setattr(torch_backend, "retain_for_current_stream", recorded.append)

        def forbid_upload(*_arguments: object) -> object:
            raise AssertionError("ready tables were uploaded again")

        monkeypatch.setattr(torch_backend, "bind_payload_bytes", forbid_upload)
        # When: The same owner acquires its ready pair twice.
        assert owner.acquire(anchor) is tables
        assert owner.acquire(anchor) is tables
        # Then: Both buffers are registered for each use without another upload.
        assert recorded == [tables.signed_view, tables.unsigned_view] * 2

    def should_refuse_modified_words_when_ready_storage_is_reauthenticated(self) -> None:
        # Given: A completed private pair whose native mutation version then changes.
        owner, anchor = OptimizerCodebookStorage(), _host_anchor()
        tables = owner.acquire(anchor)
        owner.completed(anchor, tables)
        torch_backend.logical_tensor(tables.signed_view).fill_(0)
        # When: A later invocation tries to reuse those stored words.
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            owner.acquire(anchor)
        # Then: Custody fails instead of silently refreshing or exposing changed constants.
        assert str(refused.value) == (
            "optimizer codebook storage differs from its retained word binding"
        )

    def should_allocate_for_actual_anchor_when_cached_device_does_not_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: CPU structural doubles of distinct device identities, not physical GPU proof.
        owner = OptimizerCodebookStorage()
        first_anchor, second_anchor = _host_anchor(), _host_anchor()
        first = owner.acquire(first_anchor)
        owner.completed(first_anchor, first)
        original = torch_backend.same_device
        monkeypatch.setattr(
            torch_backend,
            "same_device",
            lambda anchor, view: (
                False
                if anchor is second_anchor and view is first.signed_view
                else original(anchor, view)
            ),
        )
        # When: The native device predicate rejects the previous ready pair.
        second = owner.acquire(second_anchor)
        # Then: A fresh pair belongs to the requested anchor instead of ambient device state.
        assert second is not first
        assert torch_backend.same_device(second_anchor, second.unsigned_view)


class WhenCodebookProgramCompletionFails:
    @pytest.mark.parametrize(
        "failure",
        (
            pytest.param("launch", id="launch-before-completion"),
            pytest.param("sync", id="completion-failure"),
            pytest.param("status", id="invalid-state-status"),
            pytest.param("seal", id="receipt-construction-failure"),
        ),
    )
    def should_leave_pending_tables_unpublished_when_program_completion_fails(
        self, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        # Given: A real host adapter boundary and a counted byte-preserving upload path.
        operations = TorchOptimizerStepDeviceOperations()
        request = hybrid_request()
        upload = torch_backend.bind_payload_bytes
        uploads: list[bytes] = []

        def record_upload(
            anchor: TensorView, shape: tuple[int, ...], dtype: ElementDataType, payload: bytes
        ) -> object:
            uploads.append(payload)
            return upload(anchor, shape, dtype, payload)

        monkeypatch.setattr(torch_backend, "bind_payload_bytes", record_upload)
        # When: One invocation fails before it can expose a completed receipt.
        with monkeypatch.context() as fault:
            programs = FakeProgramModule(
                failing="decode_blockwise_moments" if failure == "launch" else None,
                refusing="decode_blockwise_moments" if failure == "status" else None,
            )
            install_program_boundary(fault, programs)

            def fail(*_arguments: object) -> object:
                raise RuntimeError("codebook completion control")

            if failure == "sync":
                fault.setattr(torch_backend, "synchronize_current_stream", fail)
            if failure == "seal":
                fault.setattr(optimizer_step_adapter, "_complete_optimizer_program", fail)
            with pytest.raises(OptimizerDeviceOperationError):
                operations.execute_optimizer_program(request)
        install_program_boundary(monkeypatch, FakeProgramModule())
        operations.execute_optimizer_program(request)
        operations.execute_optimizer_program(request)
        # Then: Failure did not promote; the later completed pair is reused without new copies.
        assert uploads == [SIGNED_CODEBOOK_BYTES, UNSIGNED_CODEBOOK_BYTES] * 2


@pytest.mark.rocm
class WhenPhysicalCodebookWordsAreLoaded:
    def should_preserve_all_words_when_another_stream_reuses_completed_tables(self) -> None:
        # Given: Actual GPU storage, every uint8 code, and separately owned device streams.
        anchor = require_gpu_anchor()
        storage = OptimizerCodebookStorage()
        module, _reset = _load_program_modules()
        device = torch_backend.logical_tensor(anchor).device
        create_stream = cast(Callable[..., torch.cuda.Stream], torch.cuda.Stream)
        producer, consumer = create_stream(device=device), create_stream(device=device)
        codes = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
        scales = torch.ones((1,), dtype=torch.float32, device=device)
        first = torch.empty((256,), dtype=torch.float32, device=device)
        second = torch.empty_like(first)
        status = torch_backend.allocate_control_flag(anchor)
        with torch.cuda.stream(producer):
            tables = storage.acquire(anchor)
            torch_backend.synchronize_current_stream(anchor)
            storage.completed(anchor, tables)
        # When: The real production decoder reads both word tables on a distinct stream.
        with torch.cuda.stream(consumer):
            assert storage.acquire(anchor) is tables
            module._clear_status_kernel[(1,)](status, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
            module._decode_blockwise_moments_kernel[(1,)](
                codes,
                scales,
                codes,
                scales,
                first,
                second,
                status,
                256,
                tables.signed_tensor,
                tables.unsigned_tensor,
                block_size=256,
                enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
            )
            torch_backend.synchronize_current_stream(anchor)
        # Then: All512 actual stored words are exact and decoder status is clean.
        assert torch_backend.read_control_flag(status) == 0
        assert tuple(int(word) for word in first.view(torch.uint32).cpu().tolist()) == (
            SIGNED_CODEBOOK_WORDS
        )
        assert tuple(int(word) for word in second.view(torch.uint32).cpu().tolist()) == (
            UNSIGNED_CODEBOOK_WORDS
        )

    def should_match_existing_canonical_codec_when_midpoints_endpoints_and_tails_are_encoded(
        self,
    ) -> None:
        # Given: Scale-one blocks preserve every input discriminator without renormalization.
        anchor = require_gpu_anchor()
        first = normalized_codebook_inputs(canonical_codec._codebook_for("signed_first_moment"))
        second = normalized_codebook_inputs(canonical_codec._codebook_for("unsigned_second_moment"))
        expected_first = canonical_codec.encode_first_moment(first)
        expected_second = canonical_codec.encode_second_moment(second)
        device = torch_backend.logical_tensor(anchor).device
        first_input, second_input = (
            torch.tensor(first, device=device),
            torch.tensor(second, device=device),
        )
        codes = tuple(torch.empty(first.shape, dtype=torch.uint8, device=device) for _ in range(2))
        scale_count = (first.size + 255) // 256
        scales = tuple(
            torch.empty((scale_count,), dtype=torch.float32, device=device) for _ in range(2)
        )
        status = torch_backend.allocate_control_flag(anchor)
        tables = OptimizerCodebookStorage().acquire(anchor)
        module, _reset = _load_program_modules()
        # When: The actual production encode/search executes its original FP64 distances/ties.
        module._clear_status_kernel[(1,)](status, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
        module._encode_blockwise_moments_kernel[(scale_count,)](
            first_input,
            second_input,
            codes[0],
            scales[0],
            codes[1],
            scales[1],
            status,
            first.size,
            tables.signed_tensor,
            tables.unsigned_tensor,
            block_size=256,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        torch_backend.synchronize_current_stream(anchor)
        # Then: Every actual code and scale bit equals the existing independent canonical codec.
        assert torch_backend.read_control_flag(status) == 0
        assert first.size % 256 != 0
        for ordinal, expected in enumerate((expected_first, expected_second)):
            assert np.array_equal(codes[ordinal].cpu().numpy(), expected.moment_code)
            assert np.array_equal(
                scales[ordinal].view(torch.uint32).cpu().numpy(),
                expected.moment_scale.view(np.uint32),
            )


class WhenProductionCodebookDataIsAuthenticated:
    @pytest.mark.parametrize(
        ("words", "declared", "expected"),
        (
            pytest.param(
                SIGNED_CODEBOOK_WORDS,
                SIGNED_CODEBOOK_SHA256,
                "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c",
                id="signed-all-256",
            ),
            pytest.param(
                UNSIGNED_CODEBOOK_WORDS,
                UNSIGNED_CODEBOOK_SHA256,
                "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821",
                id="unsigned-all-256",
            ),
        ),
    )
    def should_match_retained_payload_identity_when_every_literal_word_is_encoded(
        self,
        words: tuple[int, ...],
        declared: str,
        expected: str,
    ) -> None:
        # Given: the complete immutable words imported by the production JIT lookup
        assert type(words) is tuple and len(words) == 256

        # When: the exact little-endian fp32 payload is reconstructed without floating arithmetic
        payload = struct.pack("<256I", *words)

        # Then: both independent protected payload hashes and the source declarations agree
        assert len(payload) == 1024
        assert hashlib.sha256(payload).hexdigest() == declared == expected

    def should_have_one_positive_zero_and_asymmetric_endpoint_when_signed_words_are_decoded(
        self,
    ) -> None:
        # Given: the signed retained words used by both encode search and persisted decode
        words = SIGNED_CODEBOOK_WORDS

        # When: exact fp32 values are interpreted for order and special-code checks
        values = struct.unpack("<256f", struct.pack("<256I", *words))

        # Then: there is no old negative zero, second zero, or exact negative-one endpoint
        assert all(left < right for left, right in pairwise(values))
        assert words.count(0) == 1 and words[127] == 0
        assert 0x80000000 not in words and 0xBF800000 not in words
        assert (words[0], words[254], words[255]) == (0xBF7E3333, 0x3F7E3333, 0x3F800000)
