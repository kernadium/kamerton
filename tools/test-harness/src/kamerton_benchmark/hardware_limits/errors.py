"""A malformed diagnostic is an error, never a missing or zero measurement."""

from ..jsonio import JsonObject

# contract: honest-capability refusal class used by standalone hardware probes.
NATIVE_CAPABILITY_REFUSAL_EXIT_CODE = 5


class ConfigurationError(ValueError):
    """Refuse crossed custody, count, format, setting or output-verification evidence."""


class UnassessablePowerPolicyError(ConfigurationError):
    """The observation is structurally valid but does not establish its power policy."""


class AcquisitionError(ConfigurationError):
    """A joined failed invocation retains its actual receipt, never measured roof evidence."""

    def __init__(self, message: str, receipt: JsonObject) -> None:
        super().__init__(message)
        self.receipt = receipt
