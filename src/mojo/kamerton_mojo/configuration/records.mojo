"""Validated typed configuration records."""

from std.math import isfinite
from std.memory import bitcast

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.identities import (
    LossIdentity,
    OptimizerVariant,
)


comptime _MAXIMUM_INT32 = Int64(2147483647)
comptime _MAXIMUM_BLOCK_COUNT = Int64(100000000)


def _checked_multiply(
    left: UInt64, right: UInt64, role: String
) raises ConfigurationError -> UInt64:
    if right != 0 and left > UInt64.MAX // right:
        _ = role
        raise ConfigurationError.semantic
    return left * right


def _checked_add(
    left: UInt64, right: UInt64, role: String
) raises ConfigurationError -> UInt64:
    if left > UInt64.MAX - right:
        _ = role
        raise ConfigurationError.semantic
    return left + right


def _require_dimension(
    value: Int64, maximum: Int64, role: String
) raises ConfigurationError:
    if value < 1 or value > maximum:
        _ = role
        raise ConfigurationError.semantic


struct ModelConfiguration(ImplicitlyCopyable):
    var _input_width: Int32
    var _model_width: Int32
    var _intermediate_width: Int32
    var _block_count: Int32
    var _output_width: Int32
    var _output_bias: Bool
    var _rms_epsilon: Float64

    def __init__(
        out self,
        input_width: Int64,
        model_width: Int64,
        intermediate_width: Int64,
        block_count: Int64,
        output_width: Int64,
        output_bias: Bool,
        rms_epsilon: Float64,
    ) raises ConfigurationError:
        _require_dimension(input_width, _MAXIMUM_INT32, "input_width")
        _require_dimension(model_width, _MAXIMUM_INT32, "model_width")
        _require_dimension(
            intermediate_width, _MAXIMUM_INT32, "intermediate_width"
        )
        _require_dimension(block_count, _MAXIMUM_BLOCK_COUNT, "block_count")
        _require_dimension(output_width, _MAXIMUM_INT32, "output_width")
        if not isfinite(rms_epsilon) or rms_epsilon <= 0.0:
            raise ConfigurationError.semantic

        var model = UInt64(model_width)
        var intermediate = UInt64(intermediate_width)
        var blocks = UInt64(block_count)
        var output = UInt64(output_width)
        var input_projection = _checked_multiply(
            model, UInt64(input_width), "input projection scalar count"
        )
        var one_projection = _checked_multiply(
            model, intermediate, "one block projection scalar count"
        )
        var one_block = _checked_multiply(
            one_projection, 3, "one block matrix scalar count"
        )
        var block_matrices = _checked_multiply(
            one_block, blocks, "all block matrix scalar count"
        )
        var output_projection = _checked_multiply(
            output, model, "output projection scalar count"
        )
        var normalization_scales = _checked_multiply(
            model, blocks + 1, "normalization scale scalar count"
        )
        var total = _checked_add(
            input_projection,
            block_matrices,
            "parameter count after block matrices",
        )
        total = _checked_add(
            total, output_projection, "parameter count after output projection"
        )
        total = _checked_add(
            total, normalization_scales, "parameter count after norm scales"
        )
        total = _checked_add(
            total,
            output if output_bias else UInt64(0),
            "parameter count after output bias",
        )
        _ = _checked_multiply(total, 4, "fp32 primary parameter byte count")

        self._input_width = Int32(input_width)
        self._model_width = Int32(model_width)
        self._intermediate_width = Int32(intermediate_width)
        self._block_count = Int32(block_count)
        self._output_width = Int32(output_width)
        self._output_bias = output_bias
        self._rms_epsilon = rms_epsilon

    def input_width(self) -> Int32:
        return self._input_width

    def model_width(self) -> Int32:
        return self._model_width

    def intermediate_width(self) -> Int32:
        return self._intermediate_width

    def block_count(self) -> Int32:
        return self._block_count

    def output_width(self) -> Int32:
        return self._output_width

    def output_bias(self) -> Bool:
        return self._output_bias

    def rms_epsilon(self) -> Float64:
        return self._rms_epsilon


struct WorkloadConfiguration(ImplicitlyCopyable):
    """One positive batch and an optional explicitly selected loss."""

    var _batch_size: Int32
    var _loss_identity: Optional[LossIdentity]

    def __init__(
        out self,
        batch_size: Int64,
        loss_identity: Optional[LossIdentity],
    ) raises ConfigurationError:
        _require_dimension(batch_size, _MAXIMUM_INT32, "batch_size")
        if loss_identity:
            _ = LossIdentity(loss_identity.value()._code)
        self._batch_size = Int32(batch_size)
        self._loss_identity = loss_identity

    def batch_size(self) -> Int32:
        return self._batch_size

    def has_loss_identity(self) -> Bool:
        return Bool(self._loss_identity)

    def loss_identity(self) raises ConfigurationError -> LossIdentity:
        if not self._loss_identity:
            raise ConfigurationError.semantic
        return self._loss_identity.value()

    def validated_copy(self) raises ConfigurationError -> Self:
        var loss_identity = Optional[LossIdentity]()
        if self._loss_identity:
            loss_identity = LossIdentity(self._loss_identity.value()._code)
        return Self(Int64(self._batch_size), loss_identity)

    def matches(self, other: Self) -> Bool:
        if self._batch_size != other._batch_size:
            return False
        if Bool(self._loss_identity) != Bool(other._loss_identity):
            return False
        if not self._loss_identity:
            return True
        return (
            self._loss_identity.value()._code
            == other._loss_identity.value()._code
        )

    def matches_loss_identity(self, identifier: String) -> Bool:
        return self._loss_identity and (
            self._loss_identity.value().identifier() == identifier
        )


struct AuthenticatedInitializationInput(ImplicitlyCopyable):
    """Authenticated seed input kept outside model and workload identity."""

    var _parameter_seed: UInt64

    def __init__(out self, parameter_seed: UInt64):
        self._parameter_seed = parameter_seed

    def parameter_seed(self) -> UInt64:
        return self._parameter_seed


def _materialize_binary32(
    value: Float64, domain: UInt8, role: String
) raises ConfigurationError -> Float32:
    if not isfinite(value):
        _ = role
        raise ConfigurationError.semantic
    var materialized = Float32(value)
    if not isfinite(materialized):
        _ = role
        raise ConfigurationError.semantic
    if bitcast[DType.uint32](materialized) == UInt32(0x80000000):
        _ = role
        raise ConfigurationError.semantic
    var valid = (
        materialized
        > 0.0 if domain
        == 0 else (
            materialized >= 0.0
            and materialized < 1.0 if domain == 1 else materialized >= 0.0
        )
    )
    if not valid:
        _ = role
        raise ConfigurationError.semantic
    return materialized


struct OptimizerConfiguration(ImplicitlyCopyable):
    var _optimizer_variant: OptimizerVariant
    var _learning_rate: Float32
    var _beta_one: Float32
    var _beta_two: Float32
    var _optimizer_epsilon: Float32
    var _weight_decay: Float32

    def __init__(
        out self,
        optimizer_variant: OptimizerVariant,
        learning_rate: Float64,
        beta_one: Float64,
        beta_two: Float64,
        optimizer_epsilon: Float64,
        weight_decay: Float64,
    ) raises ConfigurationError:
        self._optimizer_variant = optimizer_variant
        self._learning_rate = _materialize_binary32(
            learning_rate, 0, "learning_rate"
        )
        self._beta_one = _materialize_binary32(beta_one, 1, "beta_one")
        self._beta_two = _materialize_binary32(beta_two, 1, "beta_two")
        self._optimizer_epsilon = _materialize_binary32(
            optimizer_epsilon, 0, "optimizer_epsilon"
        )
        self._weight_decay = _materialize_binary32(
            weight_decay, 2, "weight_decay"
        )
        var decay_fraction = Float32(
            Float64(self._learning_rate) * Float64(self._weight_decay)
        )
        if not isfinite(decay_fraction) or decay_fraction >= 1.0:
            raise ConfigurationError.semantic

    def optimizer_variant(self) -> OptimizerVariant:
        return self._optimizer_variant

    def learning_rate(self) -> Float32:
        return self._learning_rate

    def beta_one(self) -> Float32:
        return self._beta_one

    def beta_two(self) -> Float32:
        return self._beta_two

    def optimizer_epsilon(self) -> Float32:
        return self._optimizer_epsilon

    def weight_decay(self) -> Float32:
        return self._weight_decay
