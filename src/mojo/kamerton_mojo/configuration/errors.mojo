"""Stable typed configuration-admission refusals."""


@fieldwise_init
struct ConfigurationError(Equatable, ImplicitlyCopyable):
    """One closed configuration failure class."""

    var _variant: UInt8

    comptime authentication = ConfigurationError(_variant=1)
    comptime syntax = ConfigurationError(_variant=2)
    comptime semantic = ConfigurationError(_variant=3)

    def identifier(self) -> String:
        """Return the stable refusal-class identity."""
        if self == Self.authentication:
            return "authentication"
        if self == Self.syntax:
            return "syntax"
        if self == Self.semantic:
            return "semantic"
        return "unknown_configuration_error"
