using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>Refuses malformed or unauthenticated binding material before computation.</summary>
internal sealed class DataTypeBindingAuthenticationException : ArgumentException
{
    internal DataTypeBindingAuthenticationException(string message)
        : base(message) { }
}

/// <summary>Typed refusal for one structurally valid but unsupported binding request.</summary>
internal sealed record DataTypeCapabilityRefusal
{
    internal DataTypeCapabilityRefusal(string reasonCode, string? authorityReference = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(reasonCode);
        ReasonCode = reasonCode;
        AuthorityReference = authorityReference is null
            ? null
            : TensorMaterializationContract.RequireToken(authorityReference, nameof(authorityReference));
    }

    internal string? AuthorityReference { get; }

    internal string ReasonCode { get; }
}

/// <summary>Closed supported-or-refused result with no valid partial state.</summary>
internal sealed class DataTypeBindingResolution<TValue>
    where TValue : class
{
    private DataTypeBindingResolution(TValue? value, DataTypeCapabilityRefusal? refusal)
    {
        if ((value is null) == (refusal is null))
        {
            throw new ArgumentException("A data-type resolution must contain exactly one value or refusal.");
        }

        Value = value;
        Refusal = refusal;
    }

    internal DataTypeCapabilityRefusal? Refusal { get; }

    internal TValue? Value { get; }

    internal static DataTypeBindingResolution<TValue> CapabilityRefused(
        string reasonCode,
        string? authorityReference = null
    )
    {
        return new DataTypeBindingResolution<TValue>(
            null,
            new DataTypeCapabilityRefusal(reasonCode, authorityReference)
        );
    }

    internal static DataTypeBindingResolution<TValue> Supported(TValue value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return new DataTypeBindingResolution<TValue>(value, null);
    }
}

/// <summary>
/// Conversion binding port implemented at the runner composition root. Authenticated finite
/// binding enters only with its first live graph or optimizer consumer.
/// </summary>
internal interface IDataTypeBindingPort
{
    DataTypeBindingResolution<ConversionBindingResult> ResolveConversion(ConversionBindingRequest request);
}

internal static class DataTypeBindingTokens
{
    internal static ElementDType RequireDType(string token)
    {
        return token is not null && ElementDTypeContract.TryFromId(token, out ElementDType value)
            ? value
            : throw AuthenticationFailure("Element dtype token is unknown or noncanonical.");
    }

    internal static string RequireRegistryIdentity(string value, string role)
    {
        return TensorMaterializationContract.IsNonemptyPrintableToken(value)
            ? value
            : throw AuthenticationFailure($"{role} must be a nonempty printable token.");
    }

    internal static void RequireEqual(string expected, string actual, string role)
    {
        if (!string.Equals(expected, actual, StringComparison.Ordinal))
        {
            throw AuthenticationFailure($"Data-type binding {role} mismatch.");
        }
    }

    internal static DataTypeBindingAuthenticationException AuthenticationFailure(string message)
    {
        return new DataTypeBindingAuthenticationException(message);
    }
}
