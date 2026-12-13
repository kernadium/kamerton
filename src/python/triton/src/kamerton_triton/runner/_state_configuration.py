"""One designated representation projection for graph and complete-state consumers."""

from kamerton_canonical.configuration import ConfigurationRecord as CanonicalConfiguration
from kamerton_canonical.configuration import parse_configuration, validate_configuration

from kamerton_triton.configuration import AdmittedConfiguration


def target_configuration(configuration: AdmittedConfiguration) -> CanonicalConfiguration:
    """Return the independently validated contract record of one admitted configuration."""

    return validate_configuration(
        parse_configuration(
            configuration.serialize(),
            expected_byte_count=configuration.byte_count,
            expected_sha256=configuration.configuration_sha256,
        )
    )


__all__ = ["target_configuration"]
