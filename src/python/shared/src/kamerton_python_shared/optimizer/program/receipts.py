"""Optimizer port value fields; native engines alone admit requests and seal exact receipts."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import (
    Any,
    ClassVar,
    Literal,
    Never,
    Protocol,
    Self,
    TypeAliasType,
    cast,
    get_args,
    get_origin,
)

from kamerton_python_shared.data_type.storage import ConstructionTokenPredicate
from kamerton_python_shared.optimizer.program.metadata import (
    OptimizerPortBoundary,
    StorageRequestBoundary,
    require_storage_byte_extent,
    require_uniform_storage_bits,
)

type OptimizerStateTransferPurpose = Literal[
    "optimizer_state_checkpoint",
    "optimizer_reset_material",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class UniformViewRequestFields[View, Shape, DataType]:
    device_anchor: View
    shape: Shape
    byte_extent: int
    element_dtype: DataType
    fill_storage_bits: int
    _request_boundary: ClassVar[object]
    _request_error: ClassVar[type[Exception]]

    def __post_init__(self) -> None:
        cast(StorageRequestBoundary[View, Shape, DataType], self._request_boundary).require(
            self.device_anchor,
            self.shape,
            self.element_dtype,
            (
                "device anchor must be an exact TensorView",
                "uniform-view shape must be an exact TensorShape",
                "uniform-view dtype is outside ARCH-001",
            ),
        )
        require_storage_byte_extent(
            cast(_ElementCount, self.shape).checked_element_count,
            cast(_ElementByteCount, self.element_dtype).byte_count,
            self.byte_extent,
            "uniform-view",
            self._request_error,
        )
        require_uniform_storage_bits(
            cast(_ElementByteCount, self.element_dtype).byte_count,
            self.fill_storage_bits,
            self._request_error,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DownloadViewRequestFields[View, Shape, DataType, Purpose]:
    tensor_view: View
    shape: Shape
    byte_extent: int
    element_dtype: DataType
    purpose: Purpose
    _request_boundary: ClassVar[object]
    _request_error: ClassVar[type[Exception]]

    def __post_init__(self) -> None:
        cast(StorageRequestBoundary[View, Shape, DataType], self._request_boundary).require(
            self.tensor_view,
            self.shape,
            self.element_dtype,
            (
                "download source must be an exact TensorView",
                "download shape must be an exact TensorShape",
                "download dtype is outside ARCH-001",
            ),
        )
        require_storage_byte_extent(
            cast(_ElementCount, self.shape).checked_element_count,
            cast(_ElementByteCount, self.element_dtype).byte_count,
            self.byte_extent,
            "download",
            self._request_error,
        )
        if self.purpose != "optimizer_state_checkpoint":
            raise self._request_error("download purpose is outside ARCH-001")


@dataclass(frozen=True, slots=True, kw_only=True)
class UploadViewRequestFields[View, Shape, DataType, Purpose]:
    device_anchor: View
    payload: bytes
    shape: Shape
    byte_extent: int
    element_dtype: DataType
    purpose: Purpose
    _request_identity: object = field(
        default_factory=object,
        init=False,
        repr=False,
        compare=False,
    )
    _request_boundary: ClassVar[object]
    _request_error: ClassVar[type[Exception]]
    _upload_purposes: ClassVar[tuple[str, ...]] = (
        "optimizer_state_checkpoint",
        "optimizer_reset_material",
    )

    def __post_init__(self) -> None:
        cast(StorageRequestBoundary[View, Shape, DataType], self._request_boundary).require(
            self.device_anchor,
            self.shape,
            self.element_dtype,
            (
                "upload anchor must be an exact TensorView",
                "upload shape must be an exact TensorShape",
                "upload dtype is outside ARCH-001",
            ),
        )
        require_storage_byte_extent(
            cast(_ElementCount, self.shape).checked_element_count,
            cast(_ElementByteCount, self.element_dtype).byte_count,
            self.byte_extent,
            "upload",
            self._request_error,
        )
        if type(self.payload) is not bytes or len(self.payload) != self.byte_extent:
            raise self._request_error("upload payload differs from its exact extent")
        if self.purpose not in self._upload_purposes:
            raise self._request_error("upload purpose is outside ARCH-001")

    @property
    def request_identity(self) -> object:
        """Return the opaque identity retained by its completed receipt."""

        return self._request_identity


class _ElementCount(Protocol):
    @property
    def checked_element_count(self) -> int: ...


class _ElementByteCount(Protocol):
    @property
    def byte_count(self) -> int: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerArtifactDumpFields[Payloads, Identity]:
    """The existing immutable artifact DTO, bound to each facade's exact shared field types."""

    payloads: Payloads
    descriptor_identity: Identity
    _payload_type: ClassVar[type[object]]
    _identity_type: ClassVar[type[object]]
    _field_refusal_messages: ClassVar[tuple[str, str]]

    def __post_init__(self) -> None:
        if type(self.payloads) is not self._payload_type:
            raise TypeError(self._field_refusal_messages[0])
        if type(self.descriptor_identity) is not self._identity_type:
            raise TypeError(self._field_refusal_messages[1])


class CompletedReceipt:
    """Common receipt fields; native predicates check tokens never retained by this owner."""

    __slots__ = ()
    _completed: bool
    _immutability_message: ClassVar[str]
    _accept_construction_token: ClassVar[ConstructionTokenPredicate]
    _construction_message: ClassVar[str]

    def _require_construction_token(self, token: object) -> None:
        if not type(self)._accept_construction_token(token):
            raise TypeError(self._construction_message)

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError(self._immutability_message)

    @property
    def completed(self) -> bool:
        return self._completed


class RequestedReceipt[Request](CompletedReceipt):
    """Borrow an already-sealed engine-owned request."""

    __slots__ = ()
    _request: Request

    @property
    def request(self) -> Request:
        return self._request


_RECEIPT_TYPE_ARGUMENTS = 2  # (Request, View) generic arguments on concrete receipt classes.


def _require_subclass_token(
    cls: type[CompletedReceipt], accept_token: ConstructionTokenPredicate | None
) -> ConstructionTokenPredicate | None:
    if getattr(cls, "__parameters__", ()):
        if accept_token is not None:
            raise TypeError("abstract optimizer receipt base cannot bind an accept_token")
        return None
    if accept_token is None or not callable(accept_token):
        raise TypeError("optimizer receipt subclass must supply an accept_token predicate")
    return accept_token


def _bound_concrete_types(
    cls: type[object], base_class: type[object], arity: int
) -> tuple[type[object], ...]:
    for base in getattr(cls, "__orig_bases__", ()):
        origin = get_origin(base)
        if isinstance(origin, type) and issubclass(origin, base_class):
            arguments = get_args(base)
            if len(arguments) == arity and all(isinstance(arg, type) for arg in arguments):
                return cast(tuple[type[object], ...], arguments)
    raise TypeError("optimizer receipt subclass must bind concrete request and view types")


def _bind_storage_receipt(
    cls: type[OwnedViewCompletion[Any, Any]] | type[DownloadedPayloadReceipt[Any]],
    base_class: type[object],
    arity: int,
    accept_token: ConstructionTokenPredicate | None,
) -> None:
    predicate = _require_subclass_token(cls, accept_token)
    if predicate is None:
        return
    bound = _bound_concrete_types(cls, base_class, arity)
    completion_error = getattr(bound[0], "_request_error", None)
    if not (isinstance(completion_error, type) and issubclass(completion_error, Exception)):
        raise TypeError("optimizer receipt request must declare a completion error class")
    if arity == _RECEIPT_TYPE_ARGUMENTS:
        boundary = getattr(bound[0], "_request_boundary", None)
        if not isinstance(boundary, StorageRequestBoundary) or boundary.view_type is not bound[1]:
            raise TypeError("optimizer receipt view type must match its request boundary")
        assert issubclass(cls, OwnedViewCompletion)
        cls._view_type = bound[1]
    cls._accept_construction_token = staticmethod(predicate)
    cls._request_type = bound[0]
    cls._completion_error = completion_error


def _retain_completed_view_fields[View](
    receipt: object, tensor_view: View, lifetime_owner: object
) -> None:
    """Write result fields only inside the native-token-checked receipt constructors."""

    object.__setattr__(receipt, "_tensor_view", tensor_view)
    object.__setattr__(receipt, "_lifetime_owner", lifetime_owner)
    object.__setattr__(receipt, "_completed", True)


class OwnedViewCompletion[Request, View](CompletedReceipt):
    """One exact-type/owner completion operation bound to the native receipt class."""

    __slots__ = ()
    _tensor_view: View
    _lifetime_owner: object
    _request_type: ClassVar[type[object]]
    _view_type: ClassVar[type[object]]
    _completion_error: ClassVar[type[Exception]]
    _boundary_message: ClassVar[str]
    _owner_message: ClassVar[str]

    def __init_subclass__(
        cls, *, accept_token: ConstructionTokenPredicate | None = None, **kwargs: object
    ) -> None:
        super().__init_subclass__(**kwargs)
        _bind_storage_receipt(cls, OwnedViewCompletion, _RECEIPT_TYPE_ARGUMENTS, accept_token)

    def __init__(
        self,
        request: Request,
        tensor_view: View,
        lifetime_owner: object,
        construction_token: object,
    ) -> None:
        raise NotImplementedError("native receipt binds its retained field constructor")

    @classmethod
    def _complete(
        cls, request: Request, tensor_view: View, lifetime_owner: object, construction_token: object
    ) -> Self:
        if type(request) is not cls._request_type or type(tensor_view) is not cls._view_type:
            raise cls._completion_error(cls._boundary_message)
        if lifetime_owner is None:
            raise cls._completion_error(cls._owner_message)
        return cls(request, tensor_view, lifetime_owner, construction_token)

    @classmethod
    def _bind_sealer(cls, construction_token: object) -> Callable[[Request, View, object], Self]:
        def _seal(
            request: Request, tensor_view: View, lifetime_owner: object
        ) -> OwnedViewCompletion[Request, View]:
            return cls._complete(request, tensor_view, lifetime_owner, construction_token)

        return cast(Callable[[Request, View, object], Self], _seal)

    @property
    def tensor_view(self) -> View:
        return self._tensor_view


class MaterializedViewReceipt[Request, View](
    RequestedReceipt[Request], OwnedViewCompletion[Request, View]
):
    """Bind an admitted request before retaining its completed native view."""

    __slots__ = ("_completed", "_lifetime_owner", "_request", "_tensor_view")
    _immutability_message = "MaterializedUniformViewReceipt is immutable"
    _construction_message = "uniform-view receipts are completed only by an engine adapter"
    _boundary_message = "completed uniform view has invalid boundary types"
    _owner_message = "completed uniform view lacks its lifetime owner"

    def __init__(
        self,
        request: Request,
        tensor_view: View,
        lifetime_owner: object,
        construction_token: object,
    ) -> None:
        self._require_construction_token(construction_token)
        object.__setattr__(self, "_request", request)
        _retain_completed_view_fields(self, tensor_view, lifetime_owner)


class UploadedViewReceipt[Request, View](OwnedViewCompletion[Request, View]):
    """Read a completed view and opaque join, never the original upload payload."""

    __slots__ = ("_completed", "_lifetime_owner", "_request_identity", "_tensor_view")
    _request_identity: object
    _immutability_message = "UploadedStateViewReceipt is immutable"
    _construction_message = "upload receipts are completed only by an engine adapter"
    _boundary_message = "completed upload has invalid boundary types"
    _owner_message = "completed upload lacks its lifetime owner"

    def __init__(
        self,
        request: Request,
        tensor_view: View,
        lifetime_owner: object,
        construction_token: object,
    ) -> None:
        self._require_construction_token(construction_token)
        object.__setattr__(
            self, "_request_identity", cast(_RequestIdentity, request).request_identity
        )
        _retain_completed_view_fields(self, tensor_view, lifetime_owner)

    @property
    def request_identity(self) -> object:
        return self._request_identity


class DownloadedPayloadReceipt[Request](RequestedReceipt[Request]):
    """Read the exact immutable bytes retained by a native download constructor."""

    __slots__ = ("_completed", "_payload", "_request")
    _payload: bytes
    _request_type: ClassVar[type[object]]
    _completion_error: ClassVar[type[Exception]]
    _immutability_message = "DownloadedStateViewReceipt is immutable"
    _construction_message = "download receipts are completed only by an engine adapter"
    _boundary_message = "completed download has invalid boundary types"
    _extent_message = "downloaded payload differs from its exact extent"

    def __init_subclass__(
        cls, *, accept_token: ConstructionTokenPredicate | None = None, **kwargs: object
    ) -> None:
        super().__init_subclass__(**kwargs)
        _bind_storage_receipt(cls, DownloadedPayloadReceipt, 1, accept_token)

    def __init__(self, request: Request, payload: bytes, construction_token: object) -> None:
        self._require_construction_token(construction_token)
        object.__setattr__(self, "_request", request)
        object.__setattr__(self, "_payload", payload)
        object.__setattr__(self, "_completed", True)

    @classmethod
    def _complete(cls, request: Request, payload: bytes, construction_token: object) -> Self:
        if type(request) is not cls._request_type or type(payload) is not bytes:
            raise cls._completion_error(cls._boundary_message)
        if len(payload) != cast(_ByteExtent, request).byte_extent:
            raise cls._completion_error(cls._extent_message)
        return cls(request, payload, construction_token)

    @classmethod
    def _bind_sealer(cls, construction_token: object) -> Callable[[Request, bytes], Self]:
        def _seal(request: Request, payload: bytes) -> DownloadedPayloadReceipt[Request]:
            return cls._complete(request, payload, construction_token)

        return cast(Callable[[Request, bytes], Self], _seal)

    @property
    def payload(self) -> bytes:
        return self._payload


type ProgramReceiptSealer[Request, View, Receipt] = Callable[
    [Request, tuple[View, ...], tuple[object, ...]], Receipt
]


def request_union_members(alias: TypeAliasType) -> tuple[type[object], ...]:
    """Extract exact request classes from one closed PEP 695 union alias."""

    members = get_args(alias.__value__)
    if not members or any(not isinstance(member, type) for member in members):
        raise TypeError("optimizer request union must contain exact request classes")
    return cast(tuple[type[object], ...], members)


def _bound_receipt_declaration(
    cls: type[object],
) -> tuple[TypeAliasType, type[object]] | None:
    for base in getattr(cls, "__orig_bases__", ()):
        origin = get_origin(base)
        if not (isinstance(origin, type) and issubclass(origin, ExecutedProgramReceipt)):
            continue
        arguments = get_args(base)
        if (
            len(arguments) == _RECEIPT_TYPE_ARGUMENTS
            and isinstance(arguments[0], TypeAliasType)
            and isinstance(arguments[1], type)
        ):
            return arguments[0], arguments[1]
    return None


class ExecutedProgramReceipt[Request, View](RequestedReceipt[Request]):
    """Retain ordered native program outputs after exact completion and native token checks."""

    __slots__ = ("_completed", "_lifetime_owners", "_request", "_tensor_views")
    _tensor_views: tuple[View, ...]
    _lifetime_owners: tuple[object, ...]
    _receipt_boundary: ClassVar[OptimizerPortBoundary[Any, Any]]
    admitted_request_types: ClassVar[tuple[type[object], ...]]
    _boundary_message: ClassVar[str]

    def __init_subclass__(
        cls, *, accept_token: ConstructionTokenPredicate | None = None, **kwargs: object
    ) -> None:
        super().__init_subclass__(**kwargs)
        predicate = _require_subclass_token(cls, accept_token)
        if predicate is None:
            return
        declaration = _bound_receipt_declaration(cls)
        if declaration is None:
            raise TypeError(
                "optimizer receipt subclass must bind a closed request union alias and view type"
            )
        request_alias, view_type = declaration
        request_types = request_union_members(request_alias)
        boundary = getattr(request_types[0], "_program_boundary", None)
        if (
            not isinstance(boundary, OptimizerPortBoundary)
            or boundary.view_type is not view_type
            or any(
                getattr(request_type, "_program_boundary", None) is not boundary
                for request_type in request_types
            )
        ):
            raise TypeError("optimizer receipt requests must share one matching program boundary")
        cls._accept_construction_token = staticmethod(predicate)
        cls.admitted_request_types = request_types
        cls._receipt_boundary = boundary

    def __init__(
        self,
        request: Request,
        tensor_views: tuple[View, ...],
        lifetime_owners: tuple[object, ...],
        construction_token: object,
    ) -> None:
        self._require_construction_token(construction_token)
        object.__setattr__(self, "_request", request)
        object.__setattr__(self, "_tensor_views", tensor_views)
        object.__setattr__(self, "_lifetime_owners", lifetime_owners)
        object.__setattr__(self, "_completed", True)

    @classmethod
    def _complete(
        cls,
        request: Request,
        tensor_views: tuple[View, ...],
        lifetime_owners: tuple[object, ...],
        construction_token: object,
    ) -> Self:
        boundary = cls._receipt_boundary
        if (
            type(request) not in cls.admitted_request_types
            or type(tensor_views) is not tuple
            or type(lifetime_owners) is not tuple
            or len(tensor_views) != len(cast(_ProgramOutputs, request).output_specs)
            or len(lifetime_owners) != len(tensor_views)
            or any(type(view) is not boundary.view_type for view in tensor_views)
            or any(owner is None for owner in lifetime_owners)
        ):
            raise boundary.error(cls._boundary_message)
        return cls(request, tensor_views, lifetime_owners, construction_token)

    @classmethod
    def _bind_sealer(
        cls,
        construction_token: object,
    ) -> ProgramReceiptSealer[Request, View, Self]:
        """Bind one native sealing callable; the token is never retained on the class."""

        def _seal(
            request: Request,
            tensor_views: tuple[View, ...],
            lifetime_owners: tuple[object, ...],
        ) -> ExecutedProgramReceipt[Request, View]:
            """Validate and seal one completed receipt using the adapter's private token."""

            return cls._complete(request, tensor_views, lifetime_owners, construction_token)

        return cast(ProgramReceiptSealer[Request, View, Self], _seal)

    @property
    def tensor_views(self) -> tuple[View, ...]:
        return self._tensor_views


class _RequestIdentity(Protocol):
    @property
    def request_identity(self) -> object: ...


class _ByteExtent(Protocol):
    @property
    def byte_extent(self) -> int: ...


class _ProgramOutputs(Protocol):
    @property
    def output_specs(self) -> tuple[object, ...]: ...


class ExecutedResetProgramReceipt[Request, View](ExecutedProgramReceipt[Request, View]):
    """Common reset completion fields/messages; exact requests, errors and tokens stay native."""

    __slots__ = ()
    _immutability_message = "ExecutedOptimizerResetProgramReceipt is immutable"
    _construction_message = "optimizer reset receipts are completed only by an engine adapter"
    _boundary_message = "completed optimizer reset outputs are invalid"


class ExecutedUpdateProgramReceipt[Request, View](ExecutedProgramReceipt[Request, View]):
    """Common update completion fields/messages; exact requests, errors and tokens stay native."""

    __slots__ = ()
    _immutability_message = "ExecutedOptimizerProgramReceipt is immutable"
    _construction_message = "optimizer program receipts are completed only by an engine adapter"
    _boundary_message = "completed optimizer program outputs are invalid"
