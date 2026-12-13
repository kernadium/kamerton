"""Private reset scheduling and custody; numerical execution and seals remain native."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal, Protocol, TypeGuard, cast

from kamerton_canonical.configuration import ParameterShapeDescriptor
from kamerton_python_shared.configuration.metadata import ParameterShape
from kamerton_python_shared.optimizer.program.custody import (
    ResetDeviceOperations,
    ResetProgramReceiptReader,
    _CompletedProgram,
    _ProgramSignature,
)
from kamerton_python_shared.optimizer.reset.transport import (
    ResetProgramFailure,
    ResetUploadReader,
    _UploadConstructor,
    _UploadReceipt,
    _UploadRequest,
    execute_reset_program,
)
from kamerton_python_shared.optimizer.state.custody import (
    _Binary32Moment,
    _IdentifiedBinding,
    _IdentifiedCohortAges,
    _IdentifiedView,
    _MomentPair,
    _OccupiedMoment,
    occupied_optimizer_storage,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode
from kamerton_python_shared.optimizer.state.publication import (
    ResetLedgerConstructor,
    ResetPublicationSource,
    ResetResultConstructor,
)
from kamerton_python_shared.optimizer.state.registry_capture import (
    ParameterBindingFields,
    RetainedParameterSourceCheck,
    _ParameterSnapshot,
    require_retained_parameter_source,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant
from kamerton_python_shared.parameters.snapshot_ports import (
    ParameterSnapshotSource,
    ParameterSourceReader,
)


class _ResetPortBundle(Protocol):
    @property
    def device_operations(self) -> object: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetTransactionRunner[
    Configuration,
    Descriptor,
    Source,
    Current,
    Request,
    Ports,
    Authority,
    Operations,
    Binding,
    ParameterState,
    Ages,
    Parameters: _ParameterSnapshot,
    State,
    Result,
    View,
    Identity,
    Ledger,
]:
    """One reset transaction; native validation, constructors and source-read policy are bound."""

    port_type: type[Ports]
    snapshot: Callable[[str, tuple[Binding, ...]], Parameters]
    state: Callable[
        [OptimizerVariant, tuple[ParameterState, ...], Ages, str, tuple[View, ...], Identity], State
    ]
    ledger: ResetLedgerConstructor[State, Ledger]
    result: ResetResultConstructor[Parameters, Ledger, Result]
    error_type: Callable[[OptimizerStateErrorCode, str], Exception]
    authenticate: Callable[[Configuration, Source, Current, Request, Ports], Authority]
    execute: Callable[
        [Authority, Operations], tuple[tuple[Binding, ...], tuple[ParameterState, ...], Ages]
    ]
    state_identity: Callable[[Configuration], Identity]
    validate_post_state: Callable[[Authority, Parameters, Callable[[], State]], State]
    source_matches: Callable[[_ParameterSnapshot, _ParameterSnapshot], bool]
    source_reader: ParameterSourceReader[Descriptor, Binding, Parameters, OptimizerStateErrorCode]

    def run(
        self,
        configuration: Configuration,
        parameter_source: Source,
        current: Current,
        request: Request,
        ports: Ports,
    ) -> Result:
        if type(ports) is not self.port_type:
            raise self.error_type(
                OptimizerStateErrorCode.INVALID_ARTIFACT,
                "optim.reset_state requires an exact reset-port bundle",
            )
        authenticated = self.authenticate(configuration, parameter_source, current, request, ports)
        operations = cast(Operations, cast(_ResetPortBundle, ports).device_operations)
        bindings, states, ages = self.execute(authenticated, operations)
        source = cast(ResetPublicationSource[Parameters], authenticated)
        generation = source.post_parameter_generation_id
        parameters = self.snapshot(generation, bindings)
        state = self.validate_post_state(
            authenticated,
            parameters,
            lambda: self.state(
                source.current.optimizer_state.optimizer_variant,
                states,
                ages,
                generation,
                cast(
                    tuple[View, ...], tuple(binding.tensor_view for binding in parameters.bindings)
                ),
                self.state_identity(cast(Configuration, source.context.configuration)),
            ),
        )
        require_retained_parameter_source(
            source.context.parameters,
            lambda: self.source_reader.read_source(
                cast(ParameterSnapshotSource[object, Parameters], parameter_source),
                source.context.parameter_plan,
            ),
            RetainedParameterSourceCheck(
                self.source_matches,
                partial(self.error_type, OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED),
            ),
        )
        return self.result(
            parameters=parameters,
            state_and_ledger=self.ledger(
                optimizer_state=state, neuron_reset_generation_ledger=source.post_ledger
            ),
            neuron_reset_generation_ledger_payload=source.post_ledger_payload,
            neuron_reset_generation_ledger_sha256=source.post_ledger_sha256,
            event=source.event,
            event_payload=source.event_payload,
            event_sha256=source.event_sha256,
        )


class _ResetBinding(_IdentifiedBinding[object], Protocol):
    @property
    def descriptor(self) -> ParameterShapeDescriptor: ...


class _ResetParameterState(_MomentPair[_OccupiedMoment[object]], Protocol):
    @property
    def descriptor(self) -> ParameterShapeDescriptor: ...


class _ShapedDescriptor[Shape](Protocol):
    @property
    def shape(self) -> Shape: ...


def read_descriptor_shape[Shape](descriptor: _ShapedDescriptor[Shape]) -> Shape:
    """Read a typed shape from a parameter descriptor without runtime narrowing or casts."""

    return descriptor.shape


def read_receipt_views[View](receipt: _CompletedProgram[View]) -> tuple[View, ...]:
    """Read typed output views from a completed program receipt."""

    return receipt.tensor_views


class _ResetBindingPort[InputBinding, OutputBinding, View](Protocol):
    @property
    def read_view(self) -> Callable[[InputBinding], View]: ...

    @property
    def replace(self) -> Callable[[InputBinding, View], OutputBinding]: ...


@dataclass(frozen=True, slots=True)
class ResetBindingPort[InputBinding, OutputBinding, View]:
    """Typed parameter-binding view reader and descriptor-preserving replacement."""

    read_view: Callable[[InputBinding], View]
    replace: Callable[[InputBinding, View], OutputBinding]


@dataclass(frozen=True, slots=True)
class ResetReceiptPort[ProgramReceipt, View]:
    """Typed completed reset-program receipt class and output-view reader."""

    receipt_type: type[ProgramReceipt]
    read_views: Callable[[ProgramReceipt], tuple[View, ...]]


class _ResetSourceParameters[Binding](Protocol):
    @property
    def bindings(self) -> tuple[Binding, ...]: ...


class _ResetSourceContext[Binding](Protocol):
    @property
    def parameters(self) -> _ResetSourceParameters[Binding]: ...


class _ResetOptimizerState[ParameterState](Protocol):
    @property
    def parameter_states(self) -> tuple[ParameterState, ...]: ...

    @property
    def cohort_ages(self) -> _IdentifiedCohortAges[object]: ...


class _ResetCurrentState[ParameterState](Protocol):
    @property
    def optimizer_state(self) -> _ResetOptimizerState[ParameterState]: ...


class _ResetAssemblySource[Binding, ParameterState](Protocol):
    @property
    def context(self) -> _ResetSourceContext[Binding]: ...

    @property
    def current(self) -> _ResetCurrentState[ParameterState]: ...


class _ResetMaterial[Shape: ParameterShape](Protocol):
    @property
    def parameter_name(self) -> str: ...

    @property
    def axis(self) -> Literal[0, 1]: ...

    @property
    def fixed_index(self) -> int: ...

    @property
    def shape(self) -> Shape: ...

    @property
    def payload(self) -> bytes: ...


class _ProgramIdentityValue(Protocol):
    @property
    def value(self) -> str: ...


class _ResetProgramRequest(_ProgramSignature, Protocol):
    @property
    def program_identity(self) -> _ProgramIdentityValue: ...


class _ResetParameterFactory[View, Shape, ProgramRequest](Protocol):
    def __call__(
        self,
        *,
        parameter: View,
        reset_values: View,
        shape: Shape,
        axis: Literal[0, 1],
        fixed_index: int,
    ) -> ProgramRequest: ...


class _ResetBinary32Factory[View, Shape, ProgramRequest](Protocol):
    def __call__(
        self,
        *,
        first_moment: View,
        second_moment: View,
        shape: Shape,
        axis: Literal[0, 1],
        fixed_index: int,
    ) -> ProgramRequest: ...


class _ViewOwner[View](Protocol):
    @property
    def tensor_view(self) -> View: ...


class _ResetStatePolicy[View: _IdentifiedView[object]](Protocol):
    @property
    def binary32_moment(self) -> object: ...

    @property
    def view_type(self) -> type[View]: ...

    @property
    def error_type(self) -> type[Exception]: ...

    @property
    def build_error(self) -> Callable[[OptimizerStateErrorCode, str], Exception]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetRequestBindings[View, Shape: ParameterShape, ProgramRequest: _ResetProgramRequest]:
    """Named matrix-slice reset request constructors for one native program union."""

    parameter: _ResetParameterFactory[View, Shape, ProgramRequest]
    binary32: _ResetBinary32Factory[View, Shape, ProgramRequest]


@dataclass(slots=True)
class ResetAssembly[
    Binding,
    ParameterState,
    Shape: ParameterShape,
    View,
    DType,
    ProgramRequest,
    ProgramReceipt,
]:
    """Private unsealed reset session; native transitions retain Q8 and cohort-age scheduling."""

    bindings: list[Binding]
    states: list[ParameterState]
    _indices: dict[str, int]
    _upload_material: Callable[[bytes, Shape, DType, str], View]
    _execute_program: Callable[[ProgramRequest], ProgramReceipt]
    _replace_parameter: Callable[[_ResetMaterial[Shape], View, int], None]
    _reset_binary32: Callable[[_ResetMaterial[Shape], int], bool]

    def upload(
        self,
        *,
        payload: bytes,
        shape: Shape,
        element_dtype: DType,
        role: str,
    ) -> View:
        """Upload authenticated reset bytes and retain receipt lifetime custody."""

        return self._upload_material(payload, shape, element_dtype, role)

    def execute(self, request: ProgramRequest) -> ProgramReceipt:
        """Execute one native reset program and authenticate its completed receipt."""

        return self._execute_program(request)

    def reset_materials(
        self,
        materials: tuple[_ResetMaterial[Shape], ...],
        *,
        upload_dtype: DType,
        reset_q8: Callable[[ParameterState, Literal[0, 1], tuple[int, ...]], ParameterState],
        prepare_programs: Callable[[], None] | None = None,
    ) -> None:
        """Finish all uploads, then schedule parameter, binary32 and grouped Q8 resets."""

        uploaded = {
            material: self.upload(
                payload=material.payload,
                shape=material.shape,
                element_dtype=upload_dtype,
                role=material.parameter_name,
            )
            for material in materials
        }
        if prepare_programs is not None:
            prepare_programs()
        q8_indices: dict[tuple[int, Literal[0, 1]], list[int]] = {}
        for material in materials:
            parameter_number = self._indices[material.parameter_name]
            self._replace_parameter(material, uploaded[material], parameter_number)
            if not self._reset_binary32(material, parameter_number):
                q8_indices.setdefault((parameter_number, material.axis), []).append(
                    material.fixed_index
                )
        for (parameter_number, axis), fixed_indices in sorted(q8_indices.items()):
            self.states[parameter_number] = reset_q8(
                self.states[parameter_number], axis, tuple(sorted(fixed_indices))
            )


@dataclass(slots=True)
class _ResetSession[Binding, ParameterState, ProgramRequest, ProgramReceipt]:
    bindings: list[Binding]
    states: list[ParameterState]
    execute: Callable[[ProgramRequest], ProgramReceipt]


@dataclass(frozen=True, slots=True, kw_only=True)
class ResetTransitionBindings[
    Binding: _ResetBinding,
    ParameterState: _ResetParameterState,
    View: _IdentifiedView[object],
    Shape: ParameterShape,
    ProgramRequest: _ResetProgramRequest,
    ProgramReceipt: _CompletedProgram[_IdentifiedView[object]],
]:
    """Named native reset request constructors, typed record ports, and program error scope."""

    requests: ResetRequestBindings[View, Shape, ProgramRequest]
    state_types: _ResetStatePolicy[View]
    binding_port: _ResetBindingPort[Binding, Binding, View]
    receipt_port: ResetReceiptPort[ProgramReceipt, View]
    descriptor_shape: Callable[[ParameterShapeDescriptor], Shape]
    replace_binary32_state: Callable[[ParameterState, ProgramReceipt], ParameterState]
    operation_catch: tuple[type[Exception], ...]

    @staticmethod
    def binding_updater[Descriptor, BoundView, BoundBinding](
        binding_type: Callable[[Descriptor, BoundView], BoundBinding],
    ) -> ResetBindingPort[ParameterBindingFields[Descriptor, BoundView], BoundBinding, BoundView]:
        """Bind a typed view reader and descriptor-preserving binding replacement."""

        return ResetBindingPort(
            read_view=lambda previous: previous.tensor_view,
            replace=lambda previous, view: binding_type(previous.descriptor, view),
        )

    def upload_reader[
        DType,
        UploadRequest: _UploadRequest,
        UploadReceipt: _UploadReceipt[object],
    ](
        self,
        upload_request_type: _UploadConstructor[View, Shape, DType, UploadRequest],
        upload_receipt_type: type[UploadReceipt],
    ) -> ResetUploadReader[View, Shape, DType, UploadRequest, UploadReceipt]:
        """Bind native reset upload request/receipt classes using this transition's policy."""

        return ResetUploadReader(
            upload_request_type,
            upload_receipt_type,
            self.state_types.view_type,
            self.state_types.error_type,
            self._mismatch,
            self.operation_catch,
            self._operation_failed,
        )

    def _is_binary32_moment(self, value: object) -> TypeGuard[_Binary32Moment[_ViewOwner[View]]]:
        return type(value) is self.state_types.binary32_moment

    def _mismatch(self, message: str) -> Exception:
        return self.state_types.build_error(
            OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH, message
        )

    def _state_mismatch(self, message: str) -> Exception:
        return self.state_types.build_error(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH, message
        )

    def _operation_failed(self, message: str) -> Exception:
        return self.state_types.build_error(
            OptimizerStateErrorCode.DEVICE_OPERATION_FAILED, message
        )

    def _replace_parameter(
        self,
        session: _ResetSession[Binding, ParameterState, ProgramRequest, ProgramReceipt],
        material: _ResetMaterial[Shape],
        reset_values: View,
        parameter_number: int,
    ) -> None:
        binding = session.bindings[parameter_number]
        request = self.requests.parameter(
            parameter=self.binding_port.read_view(binding),
            reset_values=reset_values,
            shape=self.descriptor_shape(binding.descriptor),
            axis=material.axis,
            fixed_index=material.fixed_index,
        )
        receipt = session.execute(request)
        session.bindings[parameter_number] = self.binding_port.replace(
            binding, self.receipt_port.read_views(receipt)[0]
        )

    def _reset_binary32(
        self,
        session: _ResetSession[Binding, ParameterState, ProgramRequest, ProgramReceipt],
        material: _ResetMaterial[Shape],
        parameter_number: int,
    ) -> bool:
        previous = session.states[parameter_number]
        first: object = previous.first_moment
        second: object = previous.second_moment
        if not self._is_binary32_moment(first):
            return False
        if not self._is_binary32_moment(second):
            raise self._state_mismatch(
                "optimizer reset binary32 moment pair changed representation"
            )
        request = self.requests.binary32(
            first_moment=first.values.tensor_view,
            second_moment=second.values.tensor_view,
            shape=self.descriptor_shape(previous.descriptor),
            axis=material.axis,
            fixed_index=material.fixed_index,
        )
        receipt = session.execute(request)
        session.states[parameter_number] = self.replace_binary32_state(previous, receipt)
        return True

    def open[
        DType,
        UploadRequest: _UploadRequest,
        UploadReceipt: _UploadReceipt[object],
    ](
        self,
        authenticated: _ResetAssemblySource[Binding, ParameterState],
        operations: ResetDeviceOperations[
            UploadRequest, UploadReceipt, ProgramRequest, ProgramReceipt
        ],
        upload_reader: ResetUploadReader[View, Shape, DType, UploadRequest, UploadReceipt],
    ) -> ResetAssembly[Binding, ParameterState, Shape, View, DType, ProgramRequest, ProgramReceipt]:
        """Open one private reset session with fresh-storage custody and receipt retention."""

        optimizer_state = authenticated.current.optimizer_state
        occupied: set[object] = occupied_optimizer_storage(
            authenticated.context.parameters.bindings,
            optimizer_state,
            binary32_type=self.state_types.binary32_moment,
        )
        bindings = list(authenticated.context.parameters.bindings)
        states = list(optimizer_state.parameter_states)
        indices = {
            binding.descriptor.name.canonical_name: index for index, binding in enumerate(bindings)
        }
        anchor = self.binding_port.read_view(bindings[0])
        upload_material = upload_reader.bind_uploader(
            anchor, lambda: operations.upload_authenticated_state_view, occupied
        )
        program_receipts: list[ProgramReceipt] = []
        receipt_reader = ResetProgramReceiptReader[_IdentifiedView[object], object](
            self.state_types.view_type,
            lambda view: view.descriptor,
            self.state_types.error_type,
            self._mismatch,
        )

        def execute_program(request: ProgramRequest) -> ProgramReceipt:
            return execute_reset_program(
                request,
                lambda: operations.execute_optimizer_reset_program,
                self.receipt_port.receipt_type,
                ResetProgramFailure(
                    self.operation_catch,
                    self._operation_failed,
                    lambda: f"optimizer reset program {request.program_identity.value} failed",
                ),
                (
                    self._mismatch,
                    lambda receipt, exact_request: receipt_reader.require(
                        receipt, exact_request, occupied
                    ),
                    program_receipts.append,
                ),
            )

        session = _ResetSession(bindings=bindings, states=states, execute=execute_program)
        return ResetAssembly(
            bindings=bindings,
            states=states,
            _indices=indices,
            _upload_material=upload_material,
            _execute_program=execute_program,
            _replace_parameter=partial(self._replace_parameter, session),
            _reset_binary32=partial(self._reset_binary32, session),
        )
