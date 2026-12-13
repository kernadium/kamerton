"""Given/When/Then contracts for the Torch adapter of the optimizer reset programs.

``TorchOptimizerResetDeviceOperations`` authenticates each exact reset request, allocates fresh
outputs, launches the statically named reset programs and seals a receipt. The programs are the
recording CPU structural doubles of tests/optimizer/optimizer_program_adapter_test_support.py
(markers 1, 2, ... into each fresh output); only the device boundary is replaced. Each test fixes
one request kind or one refusal: the launched program sequence, grids, ABI arguments and flags,
which output bytes the programs replaced and which the adapter copied from the inputs, and every
refusal with its exact message.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_reset_adapter import (
    TorchOptimizerResetDeviceOperations,
)
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
)
from tests.optimizer.optimizer_program_adapter_test_support import (
    FakeProgramModule,
    binary32_column_request,
    binary32_row_request,
    code_view,
    cohort_products_request,
    fp32_view,
    install_program_boundary,
    launched_tensor,
    logical_values,
    parameter_column_request,
    parameter_row_request,
    q8_column_request,
    q8_row_request,
)

_INPUT_REFUSAL = "optimizer reset input differs from its authenticated signature"
_OUTPUT_REFUSAL = "optimizer reset output differs from its fresh signature"
_FLAG_REFUSAL = "optimizer reset refused nonfinite or invalid resident state"
_BACKEND_REFUSAL = "optimizer reset allocation/launch/completion failed"


def _execute(
    monkeypatch: pytest.MonkeyPatch, request: object, programs: FakeProgramModule
) -> tuple[ExecutedOptimizerResetProgramReceipt, list[TensorView]]:
    completed = install_program_boundary(monkeypatch, programs)
    receipt = TorchOptimizerResetDeviceOperations().execute_optimizer_reset_program(
        request  # type: ignore[arg-type]  # negative control: exactness is checked at run time
    )
    return receipt, completed


def _refusal(monkeypatch: pytest.MonkeyPatch, request: object, programs: FakeProgramModule) -> str:
    with pytest.raises(OptimizerDeviceOperationError) as refused:
        _execute(monkeypatch, request, programs)
    return str(refused.value)


class WhenASliceResetProgramRuns:
    @pytest.mark.parametrize(
        ("build", "kernel", "rows_flag", "fixed_index"),
        (
            pytest.param(
                parameter_row_request, "reset_parameter_slice", True, 1, id="parameter-row"
            ),
            pytest.param(
                parameter_column_request, "reset_parameter_slice", False, 2, id="parameter-column"
            ),
            pytest.param(
                binary32_row_request, "reset_binary32_moment_slice", True, 0, id="moment-row"
            ),
            pytest.param(
                binary32_column_request, "reset_binary32_moment_slice", False, 3, id="moment-column"
            ),
        ),
    )
    def should_launch_one_slice_program_with_the_exact_abi(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerResetProgramRequest],
        kernel: str,
        rows_flag: bool,
        fixed_index: int,
    ) -> None:
        # Given: one exact 3 x 4 slice reset request and recording programs
        programs = FakeProgramModule()
        request = build()

        # When: the adapter executes the request
        receipt, completed = _execute(monkeypatch, request, programs)

        # Then: the status clear then the one slice program ran on a one-block grid with the ABI
        launch = programs.launch_of(kernel)
        assert programs.kernels() == [("clear_status", (1,)), (kernel, (1,))]
        status = programs.launch_of("clear_status").arguments[0]
        assert launch.arguments[-5:] == (status, 12, 3, 4, fixed_index)
        assert launch.keywords == {"reset_rows": rows_flag, "block_size": 256}
        assert completed == [request.input_views[0]] and receipt.completed is True

    @pytest.mark.parametrize(
        ("build", "markers"),
        (
            pytest.param(parameter_row_request, [{1.0}], id="parameter"),
            pytest.param(binary32_row_request, [{1.0}, {2.0}], id="moments"),
            pytest.param(cohort_products_request, [{1.0}, {2.0}], id="cohort-products"),
        ),
    )
    def should_publish_fresh_outputs_holding_only_what_the_programs_wrote(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerResetProgramRequest],
        markers: list[set[float]],
    ) -> None:
        # Given: one exact request whose inputs hold values no program writes
        request = build()
        inputs = {view.descriptor.storage_identity for view in request.input_views}

        # When: the adapter executes and seals it
        receipt, _completed = _execute(monkeypatch, request, FakeProgramModule())

        # Then: each output holds its program's marker in storage no input owns
        assert receipt.request is request
        assert [set(logical_values(view)) for view in receipt.tensor_views] == markers
        assert all(view.descriptor.storage_identity not in inputs for view in receipt.tensor_views)


class WhenTheCohortProductResetRuns:
    def should_pass_the_selected_cohort_ordinal_on_a_one_block_grid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one exact four-cohort product reset for cohort 2
        programs = FakeProgramModule()

        # When: the adapter executes it
        _execute(monkeypatch, cohort_products_request(), programs)

        # Then: the product program received the element count and the cohort ordinal
        launch = programs.launch_of("reset_cohort_products")
        assert programs.kernels() == [("clear_status", (1,)), ("reset_cohort_products", (1,))]
        assert launch.arguments[5:] == (4, 2) and launch.keywords == {"block_size": 256}


class WhenAQ8MomentResetRuns:
    @pytest.mark.parametrize(
        ("build", "rows_flag", "fixed_index", "touched"),
        (
            pytest.param(q8_row_request, True, 0, (0,), id="row-touches-block-0"),
            pytest.param(q8_column_request, False, 5, (0, 1), id="column-touches-blocks-0-1"),
        ),
    )
    def should_decode_zero_and_reencode_only_the_touched_blocks(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerResetProgramRequest],
        rows_flag: bool,
        fixed_index: int,
        touched: tuple[int, ...],
    ) -> None:
        # Given: a 3 x 200 q8 moment pair (three blocks) and recording programs
        programs = FakeProgramModule()
        request = build()

        # When: the adapter executes the q8 reset
        receipt, _completed = _execute(monkeypatch, request, programs)

        # Then: decode, one zeroing launch, one encode per touched block; the rest keeps its bytes
        assert programs.kernels() == [
            ("clear_status", (1,)),
            ("decode_blockwise_moments", (3,)),
            ("zero_private_moment_slice", (3,)),
            *[("encode_blockwise_moments", (1,))] * len(touched),
        ]
        zeroing = programs.launch_of("zero_private_moment_slice")
        assert zeroing.arguments[2:] == (600, 200, fixed_index)
        assert zeroing.keywords == {"reset_rows": rows_flag, "block_size": 256}
        stop = 256 * len(touched)
        first_code, first_scale, second_code, second_scale = (
            logical_values(view) for view in receipt.tensor_views
        )
        assert first_code == [1.0] * stop + [11.0] * (600 - stop)
        assert second_code == [3.0] * stop + [13.0] * (600 - stop)
        assert first_scale == [2.0] * len(touched) + [0.25] * (3 - len(touched))
        assert second_scale == [4.0] * len(touched) + [0.125] * (3 - len(touched))

    def should_encode_the_partial_last_block_with_its_true_extent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a reset of row 2 (elements 400..599): block 1 and the 88-element block 2
        programs = FakeProgramModule()
        request = replace(q8_row_request(), fixed_indices=(2,), touched_blocks=(1, 2))

        # When: the adapter executes it
        _execute(monkeypatch, request, programs)

        # Then: the last encode launch covers elements 512..600 and the third scale only
        encode = [item for item in programs.launches if item.kernel == "encode_blockwise_moments"][
            -1
        ]
        assert [launched_tensor(argument).numel() for argument in encode.arguments[:6]] == [
            88,
            88,
            88,
            1,
            88,
            1,
        ]
        assert encode.arguments[7] == 88


def _transposed_moment() -> TensorView:
    tensor = torch.full((4, 3), 0.25, dtype=torch.float32).transpose(0, 1)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform((1, 0), (1, 1)))


def _requires_grad_moment() -> TensorView:
    return torch_backend.admit_contiguous_tensor(
        torch.full((3, 4), 0.25, dtype=torch.float32, requires_grad=True)
    )


class WhenAResetRequestFailsAuthentication:
    @pytest.mark.parametrize(
        "second_moment",
        (
            pytest.param(lambda: fp32_view((4, 3)), id="foreign-shape"),
            pytest.param(lambda: code_view((3, 4)), id="uint8-instead-of-fp32"),
            pytest.param(_transposed_moment, id="not-contiguous-row-major"),
            pytest.param(_requires_grad_moment, id="requires-grad"),
        ),
    )
    def should_refuse_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, second_moment: Callable[[], TensorView]
    ) -> None:
        # Given: a binary32 moment reset whose second moment differs from its signature
        programs = FakeProgramModule()
        view = second_moment()
        request = replace(binary32_row_request(), second_moment=view)

        # When: the adapter executes it
        message = _refusal(monkeypatch, request, programs)

        # Then: the input signature refusal is raised and no program was launched
        assert (message, programs.kernels()) == (_INPUT_REFUSAL, [])

    def should_refuse_two_inputs_that_share_one_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a moment reset whose first and second moments are one admitted view
        shared = fp32_view((3, 4))
        request = replace(binary32_row_request(), first_moment=shared, second_moment=shared)
        programs = FakeProgramModule()

        # When: the adapter executes it
        message = _refusal(monkeypatch, request, programs)

        # Then: aliasing is an input signature refusal before any launch
        assert (message, programs.kernels()) == (_INPUT_REFUSAL, [])

    def should_refuse_an_input_the_device_predicate_rejects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a device boundary that finds no executable device for the inputs
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: False)

        # When: the adapter executes an otherwise exact request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerResetDeviceOperations().execute_optimizer_reset_program(
                cohort_products_request()
            )

        # Then: the device predicate refuses the input signature before any launch
        assert (str(refused.value), programs.kernels()) == (_INPUT_REFUSAL, [])

    def should_refuse_a_request_that_is_not_an_exact_reset_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an object that is not one of the closed reset request types
        programs = FakeProgramModule()

        # When: the adapter is asked to execute it
        message = _refusal(monkeypatch, object(), programs)

        # Then: exactness is refused before any device work
        assert (message, programs.kernels()) == (
            "optimizer reset program request must be exact",
            [],
        )


class WhenAResetProgramFailsOnTheDevice:
    @pytest.mark.parametrize(
        ("build", "kernel"),
        (
            pytest.param(parameter_column_request, "reset_parameter_slice", id="parameter"),
            pytest.param(binary32_column_request, "reset_binary32_moment_slice", id="moments"),
            pytest.param(q8_row_request, "encode_blockwise_moments", id="q8-encode"),
            pytest.param(cohort_products_request, "reset_cohort_products", id="cohort-products"),
        ),
    )
    def should_refuse_publication_when_the_program_sets_the_status_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerResetProgramRequest],
        kernel: str,
    ) -> None:
        # Given: a program that reports invalid resident state through the status word
        programs = FakeProgramModule(refusing=kernel)

        # When: the adapter executes the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            _execute(monkeypatch, build(), programs)

        # Then: no receipt is published and the refusal names invalid resident state
        assert str(refused.value) == _FLAG_REFUSAL

    def should_chain_a_launch_failure_as_a_typed_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a q8 decode program whose launch fails in the backend
        programs = FakeProgramModule(failing="decode_blockwise_moments")

        # When: the adapter executes a q8 reset
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            _execute(monkeypatch, q8_row_request(), programs)

        # Then: the failure is typed, keeps its cause, and nothing after decode launched
        assert str(refused.value) == _BACKEND_REFUSAL
        assert str(refused.value.__cause__) == "synthetic device-program failure"
        assert [name for name, _grid in programs.kernels()] == [
            "clear_status",
            "decode_blockwise_moments",
        ]

    def should_refuse_an_output_that_is_not_fresh_exact_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an allocator that returns one of the request's own input storages
        request = cohort_products_request()
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        reused = torch_backend.logical_tensor(request.first_beta_product)
        monkeypatch.setattr(torch_backend, "allocate_tensor", lambda *_arguments: reused)

        # When: the adapter executes the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerResetDeviceOperations().execute_optimizer_reset_program(request)

        # Then: publication is refused after the launches completed
        assert str(refused.value) == _OUTPUT_REFUSAL
        assert [name for name, _grid in programs.kernels()] == [
            "clear_status",
            "reset_cohort_products",
        ]
