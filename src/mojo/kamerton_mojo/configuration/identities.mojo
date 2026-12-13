"""Closed configuration identity registries."""

from kamerton_mojo.configuration.errors import ConfigurationError


struct LossIdentity(ImplicitlyCopyable):
    var _code: UInt8

    def __init__(out self, code: UInt8) raises ConfigurationError:
        if code > 1:
            raise ConfigurationError.syntax
        self._code = code

    @staticmethod
    def from_identifier(value: String) raises ConfigurationError -> Self:
        if value == "mean_squared_error":
            return Self(0)
        if value == "softmax_cross_entropy":
            return Self(1)
        raise ConfigurationError.syntax

    def identifier(self) -> String:
        return (
            "mean_squared_error" if self._code == 0 else "softmax_cross_entropy"
        )


struct OptimizerVariant(ImplicitlyCopyable):
    var _code: UInt8

    def __init__(out self, code: UInt8) raises ConfigurationError:
        if code > 1:
            raise ConfigurationError.syntax
        self._code = code

    @staticmethod
    def from_identifier(value: String) raises ConfigurationError -> Self:
        if value == "adamw32":
            return Self(0)
        if value == "hybrid_blockwise_adamw8bit":
            return Self(1)
        raise ConfigurationError.syntax

    def identifier(self) -> String:
        return "adamw32" if self._code == 0 else "hybrid_blockwise_adamw8bit"


struct NumericDataType(ImplicitlyCopyable):
    var _code: UInt8

    def __init__(out self, code: UInt8) raises ConfigurationError:
        if code > 3:
            raise ConfigurationError.syntax
        self._code = code

    @staticmethod
    def from_identifier(value: String) raises ConfigurationError -> Self:
        if value == "fp16":
            return Self(0)
        if value == "bf16":
            return Self(1)
        if value == "fp32":
            return Self(2)
        if value == "fp64":
            return Self(3)
        raise ConfigurationError.syntax

    def identifier(self) -> String:
        if self._code == 0:
            return "fp16"
        if self._code == 1:
            return "bf16"
        if self._code == 2:
            return "fp32"
        return "fp64"

    def is_fp32(self) -> Bool:
        return self._code == 2

    def is_fp64(self) -> Bool:
        return self._code == 3
