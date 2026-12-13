using System;

namespace Kamerton.DataTypes;

/// <summary>Signals NUMERICS-001 atomic non-finite failure on any route.</summary>
public sealed class NonFiniteException : ArithmeticException
{
    internal NonFiniteException(string message)
        : base(message) { }

    /// <summary>Gets the non-finite failure identity without parsing the message.</summary>
    public string Code { get; } = "non_finite";
}
