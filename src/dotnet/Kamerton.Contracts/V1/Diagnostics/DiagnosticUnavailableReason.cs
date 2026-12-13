namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Closed identities for required diagnostic cells whose source is unavailable.</summary>
internal enum DiagnosticUnavailableReasonCode
{
    ActivationSourceUnavailable,
    GradientSourceUnavailable,
    LossSourceUnavailable,
    GateSourceUnavailable,
    ParameterSourceUnavailable,
    UpdateSourceUnavailable,
    OptimizerMomentSourceUnavailable,
    QuantizationSourceUnavailable,
}

/// <summary>Structured not-available evidence; omission and null are not variants.</summary>
internal sealed record DiagnosticUnavailableReason
{
    private DiagnosticUnavailableReason(DiagnosticUnavailableReasonCode value, string reasonCode, string message)
    {
        Value = value;
        ReasonCode = reasonCode;
        Message = message;
    }

    internal string Message { get; }

    internal string ReasonCode { get; }

    internal DiagnosticUnavailableReasonCode Value { get; }

    internal static DiagnosticUnavailableReason From(DiagnosticUnavailableReasonCode value)
    {
        return value switch
        {
            DiagnosticUnavailableReasonCode.ActivationSourceUnavailable => new(
                value,
                "activation_source_unavailable",
                "The authenticated activation snapshot does not contain this required value."
            ),
            DiagnosticUnavailableReasonCode.GradientSourceUnavailable => new(
                value,
                "gradient_source_unavailable",
                "The authenticated gradient snapshot does not contain this required value."
            ),
            DiagnosticUnavailableReasonCode.LossSourceUnavailable => new(
                value,
                "loss_source_unavailable",
                "The authenticated per-sample loss snapshot does not contain this required value."
            ),
            DiagnosticUnavailableReasonCode.GateSourceUnavailable => new(
                value,
                "gate_source_unavailable",
                "The authenticated gate snapshot does not contain this required value."
            ),
            DiagnosticUnavailableReasonCode.ParameterSourceUnavailable => new(
                value,
                "parameter_source_unavailable",
                "The authenticated parameter snapshot does not contain this required value."
            ),
            DiagnosticUnavailableReasonCode.UpdateSourceUnavailable => new(
                value,
                "update_source_unavailable",
                "The authenticated gradient or optimizer snapshot cannot form this hypothetical update."
            ),
            DiagnosticUnavailableReasonCode.OptimizerMomentSourceUnavailable => new(
                value,
                "optimizer_moment_source_unavailable",
                "The authenticated optimizer snapshot does not contain this required moment."
            ),
            DiagnosticUnavailableReasonCode.QuantizationSourceUnavailable => new(
                value,
                "quantization_source_unavailable",
                "This parameter is not q8-backed or its authenticated q8 codebook is unavailable."
            ),
            _ => throw new DiagnosticException("Diagnostic unavailable reason is outside the closed registry."),
        };
    }
}
