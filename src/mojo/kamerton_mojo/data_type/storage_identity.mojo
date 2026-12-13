"""Opaque printable and allocation-retaining storage identities."""

from std.memory import ArcPointer

from kamerton_mojo.data_type.errors import DataTypeError


struct StorageIdentity(Movable):
    var _value: String

    def __init__(out self, value: String) raises DataTypeError:
        var bytes = value.as_bytes()
        if len(bytes) == 0:
            raise DataTypeError.unsupported_view
        for character in bytes:
            if character < 33 or character > 126:
                raise DataTypeError.unsupported_view
        self._value = value

    def copy(self) raises DataTypeError -> Self:
        return Self(self._value)

    def value(self) -> String:
        return self._value


struct RetainedStorageIdentity(Movable):
    """Identity token that keeps its source allocation alive."""

    var _storage_owner: ArcPointer[List[UInt64]]
    var _identity: StorageIdentity

    def __init__(
        out self, var storage_owner: ArcPointer[List[UInt64]]
    ) raises DataTypeError:
        self._identity = StorageIdentity(
            "mojo_storage:" + String(storage_owner[].unsafe_ptr())
        )
        self._storage_owner = storage_owner^

    def copy(self) raises DataTypeError -> Self:
        return Self(self._storage_owner.copy())

    def value(self) -> String:
        return self._identity.value()
