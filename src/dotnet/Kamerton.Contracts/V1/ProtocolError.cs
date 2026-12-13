using System;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Stable machine reason and human-readable explanation for a failed operation.</summary>
public sealed class ProtocolError
{
    /// <summary>Creates one closed error variant.</summary>
    [JsonConstructor]
    public ProtocolError(string reasonCode, string message, string? reachedRoute = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(reasonCode);
        ArgumentException.ThrowIfNullOrWhiteSpace(message);
        bool operationNotImplemented = string.Equals(
            reasonCode,
            ProtocolConstants.OperationNotImplementedReasonCode,
            StringComparison.Ordinal
        );
        if (operationNotImplemented && string.IsNullOrWhiteSpace(reachedRoute))
        {
            throw new ArgumentException("The reached operation route is required.", nameof(reachedRoute));
        }

        if (!operationNotImplemented && reachedRoute is not null)
        {
            throw new ArgumentException(
                "reached_route is reserved for operation_not_implemented.",
                nameof(reachedRoute)
            );
        }

        ReasonCode = reasonCode;
        Message = message;
        ReachedRoute = reachedRoute;
    }

    /// <summary>Gets the stable shared failure reason code.</summary>
    [JsonPropertyName("reason_code"), JsonPropertyOrder(0)]
    public string ReasonCode { get; }

    /// <summary>Gets the human-readable failure explanation.</summary>
    [JsonPropertyName("message"), JsonPropertyOrder(1)]
    public string Message { get; }

    /// <summary>Gets the exact reached operation route for an unimplemented operation.</summary>
    [JsonPropertyName("reached_route"), JsonPropertyOrder(2)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReachedRoute { get; }
}
