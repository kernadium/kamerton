namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Positive receipt emitted only after every reset postcondition agrees exactly.</summary>
internal sealed record CompletedResetValidation(
    string PreParameterGenerationId,
    string PostParameterGenerationId,
    string ResetEventSha256,
    int ValidatedSelectionCount
);
