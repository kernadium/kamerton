"""Shared authenticated-configuration boundary for Triton engine operations."""

from __future__ import annotations

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    parse_configuration,
)


class ConfigurationAuthenticationError(ValueError):
    """The claimed admitted configuration no longer reproduces its owned bytes."""


def reauthenticate_configuration(
    configuration: AdmittedConfiguration,
) -> AdmittedConfiguration:
    """Rebuild one exact admitted configuration from its retained identity and bytes."""

    if type(configuration) is not AdmittedConfiguration:
        raise ConfigurationAuthenticationError(
            "engine operations require an exact AdmittedConfiguration"
        )
    try:
        payload = configuration.serialize()
        return parse_configuration(
            payload,
            expected_byte_count=configuration.byte_count,
            expected_sha256=configuration.configuration_sha256,
        )
    except (AttributeError, ConfigurationError) as error:
        raise ConfigurationAuthenticationError(
            "engine operation could not reauthenticate the configuration"
        ) from error
