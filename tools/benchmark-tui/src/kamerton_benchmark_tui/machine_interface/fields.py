"""Typed, path-labelled reads from the harness's JSON documents.

The harness validates every document against its published schema before printing it. This
client still checks each field it reads, so a version or shape it does not understand fails
loudly with the field's path instead of rendering something wrong.
"""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal, InvalidOperation


class HarnessProtocolError(Exception):
    """Harness output this client cannot read: bytes, version or shape."""


class Fields:
    """One JSON object of the machine interface, read field by field."""

    def __init__(self, value: object, path: str) -> None:
        if not isinstance(value, dict) or not all(isinstance(name, str) for name in value):
            raise HarnessProtocolError(f"{path} must be a JSON object")
        self._values: dict[str, object] = value
        self.path = path

    def has(self, name: str) -> bool:
        return name in self._values

    def exact_names(self, names: frozenset[str]) -> None:
        if self._values.keys() != names:
            raise HarnessProtocolError(f"{self.path} has missing or unknown fields")

    def _required(self, name: str) -> object:
        if name not in self._values:
            raise HarnessProtocolError(f"{self.path}.{name} is missing")
        return self._values[name]

    def text(self, name: str) -> str:
        value = self._required(name)
        if not isinstance(value, str):
            raise HarnessProtocolError(f"{self.path}.{name} must be a string")
        return value

    def optional_text(self, name: str) -> str | None:
        if self._values.get(name) is None:
            return None
        return self.text(name)

    def decimal_text(self, name: str) -> str:
        value = self.text(name)
        try:
            finite = Decimal(value).is_finite()
        except InvalidOperation:
            finite = False
        if not finite:
            raise HarnessProtocolError(f"{self.path}.{name} must be a finite decimal string")
        return value

    def choice(self, name: str, allowed: frozenset[str]) -> str:
        value = self.text(name)
        if value not in allowed:
            raise HarnessProtocolError(f"{self.path}.{name} has unknown value {value!r}")
        return value

    def integer(self, name: str) -> int:
        value = self._required(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise HarnessProtocolError(f"{self.path}.{name} must be an integer")
        return value

    def optional_integer(self, name: str) -> int | None:
        if self._values.get(name) is None:
            return None
        return self.integer(name)

    def flag(self, name: str) -> bool:
        value = self._required(name)
        if not isinstance(value, bool):
            raise HarnessProtocolError(f"{self.path}.{name} must be true or false")
        return value

    def constant(self, name: str, expected: object) -> None:
        value = self._required(name)
        if value != expected or isinstance(value, bool) != isinstance(expected, bool):
            raise HarnessProtocolError(f"{self.path}.{name} must be {expected!r}")

    def child(self, name: str) -> Fields:
        return Fields(self._required(name), f"{self.path}.{name}")

    def optional_child(self, name: str) -> Fields | None:
        if self._values.get(name) is None:
            return None
        return self.child(name)

    def _array(self, name: str) -> list[object]:
        value = self._required(name)
        if not isinstance(value, list):
            raise HarnessProtocolError(f"{self.path}.{name} must be an array")
        return value

    def children(self, name: str) -> Iterator[Fields]:
        for index, value in enumerate(self._array(name)):
            yield Fields(value, f"{self.path}.{name}[{index}]")

    def texts(self, name: str) -> tuple[str, ...]:
        values = self._array(name)
        if not all(isinstance(value, str) for value in values):
            raise HarnessProtocolError(f"{self.path}.{name} must contain only strings")
        return tuple(str(value) for value in values)

    def decimal_texts(self, name: str) -> tuple[str, ...]:
        values = self._array(name)
        result: list[str] = []
        for index, value in enumerate(values):
            if not isinstance(value, str):
                raise HarnessProtocolError(f"{self.path}.{name}[{index}] must be a string")
            try:
                finite = Decimal(value).is_finite()
            except InvalidOperation:
                finite = False
            if not finite:
                raise HarnessProtocolError(
                    f"{self.path}.{name}[{index}] must be a finite decimal string"
                )
            result.append(value)
        return tuple(result)
