"""Backend-free configuration metadata and byte identity; native callbacks own admission."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class ConfigurationSnapshotReader[Configuration]:
    """Rebuild canonical bytes through exact native parsers with their original catch set."""

    configuration_type: type[Configuration]
    serialize: Callable[[Configuration], bytes]
    parse: Callable[[bytes, int, str], Configuration]
    caught_errors: tuple[type[Exception], ...]
    refusal: Callable[[str], Exception]

    def snapshot(
        self, configuration: Configuration, messages: tuple[str, str]
    ) -> tuple[Configuration, str]:
        if type(configuration) is not self.configuration_type:
            raise self.refusal(messages[0])
        try:
            payload = self.serialize(configuration)
            digest = hashlib.sha256(payload).hexdigest()
            return self.parse(payload, len(payload), digest), digest
        except self.caught_errors as error:
            raise self.refusal(messages[1]) from error


class ParameterName(Protocol):
    @property
    def canonical_name(self) -> str: ...


class ParameterShape(Protocol):
    @property
    def dimensions(self) -> tuple[int, ...]: ...

    @property
    def checked_element_count(self) -> int: ...


class ParameterDescriptor(Protocol):
    @property
    def name(self) -> ParameterName: ...

    @property
    def shape(self) -> ParameterShape: ...

    @property
    def kind(self) -> str: ...

    @property
    def graph_role(self) -> str: ...

    @property
    def block_ordinal(self) -> int | None: ...


class ModelDimensions(Protocol):
    @property
    def input_width(self) -> int: ...

    @property
    def model_width(self) -> int: ...

    @property
    def intermediate_width(self) -> int: ...

    @property
    def block_count(self) -> int: ...


class OptimizerModelDimensions(ModelDimensions, Protocol):
    @property
    def output_width(self) -> int: ...


class OptimizerScalars(Protocol):
    @property
    def learning_rate(self) -> float: ...

    @property
    def beta_one(self) -> float: ...

    @property
    def beta_two(self) -> float: ...

    @property
    def optimizer_epsilon(self) -> float: ...

    @property
    def weight_decay(self) -> float: ...
