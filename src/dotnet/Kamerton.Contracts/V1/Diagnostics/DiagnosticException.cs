using System;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Typed diagnostics refusal with an optional operation-specific stable identity.</summary>
internal sealed class DiagnosticException : Exception
{
    internal DiagnosticException(string message)
        : base(message) { }

    internal DiagnosticException(string message, Exception innerException)
        : base(message, innerException) { }

    internal DiagnosticException(CompletedResetValidationRule rule, string message)
        : base(message)
    {
        CompletedResetRule = rule;
        ErrorId = CompletedResetValidationRuleContract.GetId(rule);
    }

    internal DiagnosticException(CompletedResetValidationRule rule, string message, Exception innerException)
        : base(message, innerException)
    {
        CompletedResetRule = rule;
        ErrorId = CompletedResetValidationRuleContract.GetId(rule);
    }

    internal CompletedResetValidationRule? CompletedResetRule { get; }

    internal string? ErrorId { get; }
}
