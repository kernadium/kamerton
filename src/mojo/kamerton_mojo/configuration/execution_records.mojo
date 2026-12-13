"""Validated provider, target, dtype and materialization configuration values."""

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.identities import (
    NumericDataType,
)


def _require_identifier(value: String, role: String) raises ConfigurationError:
    var bytes = value.as_bytes()
    if len(bytes) == 0 or bytes[0] < 97 or bytes[0] > 122:
        _ = role
        raise ConfigurationError.syntax
    var follows_separator = False
    for index in range(1, len(bytes)):
        var character = bytes[index]
        var ordinary = (
            (character >= 97 and character <= 122)
            or (character >= 48 and character <= 57)
            or character == 95
        )
        if ordinary:
            follows_separator = False
        elif (character == 46 or character == 45) and not follows_separator:
            follows_separator = True
        else:
            _ = role
            raise ConfigurationError.syntax
    if follows_separator:
        _ = role
        raise ConfigurationError.syntax


@fieldwise_init
struct ExecutionRoute(Equatable, ImplicitlyCopyable):
    """Six-field execution route shared by request and validated configuration."""

    var _engine_id: String
    var _backend_id: String
    var _provider_id: String
    var _configuration_id: String
    var _target_id: String
    var _device_id: String

    def engine_id(self) -> String:
        return self._engine_id

    def backend_id(self) -> String:
        return self._backend_id

    def provider_id(self) -> String:
        return self._provider_id

    def configuration_id(self) -> String:
        return self._configuration_id

    def target_id(self) -> String:
        return self._target_id

    def device_id(self) -> String:
        return self._device_id


struct ExecutionConfiguration(Copyable, Movable):
    var _route: ExecutionRoute
    var _master_data_type: NumericDataType
    var _compute_data_type: NumericDataType
    var _accumulation_data_type: NumericDataType
    var _storage_data_type: NumericDataType
    var _materialization_permission: String

    def __init__(
        out self,
        engine_id: String,
        backend_id: String,
        provider_id: String,
        configuration_id: String,
        target_id: String,
        device_id: String,
        master_data_type: NumericDataType,
        compute_data_type: NumericDataType,
        accumulation_data_type: NumericDataType,
        storage_data_type: NumericDataType,
        materialization_permission: String,
    ) raises ConfigurationError:
        _require_identifier(engine_id, "engine_id")
        _require_identifier(backend_id, "backend_id")
        _require_identifier(provider_id, "provider_id")
        _require_identifier(configuration_id, "configuration_id")
        _require_identifier(target_id, "target_id")
        _require_identifier(device_id, "device_id")
        _require_identifier(
            materialization_permission, "materialization_permission"
        )
        if not master_data_type.is_fp32():
            raise ConfigurationError.semantic
        if compute_data_type.is_fp64() or storage_data_type.is_fp64():
            raise ConfigurationError.semantic
        if (
            not accumulation_data_type.is_fp32()
            and not accumulation_data_type.is_fp64()
        ):
            raise ConfigurationError.semantic
        self._route = ExecutionRoute(
            _engine_id=engine_id,
            _backend_id=backend_id,
            _provider_id=provider_id,
            _configuration_id=configuration_id,
            _target_id=target_id,
            _device_id=device_id,
        )
        self._master_data_type = master_data_type
        self._compute_data_type = compute_data_type
        self._accumulation_data_type = accumulation_data_type
        self._storage_data_type = storage_data_type
        self._materialization_permission = materialization_permission

    def route(self) -> ExecutionRoute:
        return self._route

    def master_data_type(self) -> NumericDataType:
        return self._master_data_type

    def compute_data_type(self) -> NumericDataType:
        return self._compute_data_type

    def accumulation_data_type(self) -> NumericDataType:
        return self._accumulation_data_type

    def storage_data_type(self) -> NumericDataType:
        return self._storage_data_type

    def materialization_permission(self) -> String:
        return self._materialization_permission
