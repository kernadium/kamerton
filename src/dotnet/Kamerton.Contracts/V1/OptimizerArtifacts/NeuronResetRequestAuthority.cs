using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Caller-owned source binding; its default is not authenticated reset authority.</summary>
internal readonly record struct ResetConfigurationInput(
    string Identity,
    string Sha256,
    OptimizerParameterGenerationId Generation,
    string ParameterSeed
);

/// <summary>One caller-owned selection action, not four interchangeable reset strings.</summary>
internal readonly record struct ResetActionInput(
    IReadOnlyList<NeuronCoordinate>? Coordinates,
    string IdentitySha256,
    string? PolicySha256,
    string PrngSemanticsId
);

/// <summary>Borrowed wire ledger inputs; the authority copies them only at the original admission point.</summary>
internal readonly ref struct ResetLedgerInput(ReadOnlySpan<byte> payload, string sha256, string initializationSha256)
{
    internal ReadOnlySpan<byte> Payload { get; } = payload;
    internal string Sha256 { get; } = sha256;
    internal string InitializationSha256 { get; } = initializationSha256;
}

/// <summary>Immutable external authorities for one engine-local neuron-reset operation.</summary>
internal sealed class NeuronResetRequestAuthority
{
    private readonly byte[] generationLedgerPayload;
    private readonly ReadOnlyCollection<NeuronCoordinate> selectedCoordinates;

    internal NeuronResetRequestAuthority(
        ResetConfigurationInput configuration,
        ResetActionInput action,
        ResetLedgerInput ledger
    )
    {
        ConfigurationIdentity = configuration.Identity
            ?? throw new OptimizerException("Reset configuration identity is missing.");
        ConfigurationSha256 = configuration.Sha256
            ?? throw new OptimizerException("Reset configuration SHA-256 is missing.");
        CurrentParameterGenerationId = configuration.Generation
            ?? throw new OptimizerException("Reset parameter generation identity is missing.");
        ParameterSeedIdentity = configuration.ParameterSeed
            ?? throw new OptimizerException("Reset parameter-seed identity is missing.");
        selectedCoordinates = CaptureCoordinates(action.Coordinates);
        generationLedgerPayload = ledger.Payload.ToArray();
        GenerationLedgerSha256 = ledger.Sha256
            ?? throw new OptimizerException("Reset generation-ledger SHA-256 is missing.");
        InitializationEventIdentitySha256 = ledger.InitializationSha256
            ?? throw new OptimizerException("Reset initialization-event identity is missing.");
        ActionIdentitySha256 = action.IdentitySha256
            ?? throw new OptimizerException("Reset action identity is missing.");
        PolicyIdentitySha256 = action.PolicySha256;
        PrngSemanticsId = action.PrngSemanticsId ?? throw new OptimizerException("Reset PRNG semantics are missing.");
    }

    internal string ActionIdentitySha256 { get; }

    internal string ConfigurationIdentity { get; }

    internal string ConfigurationSha256 { get; }

    internal OptimizerParameterGenerationId CurrentParameterGenerationId { get; }

    internal ReadOnlySpan<byte> GenerationLedgerPayload => generationLedgerPayload;

    internal string GenerationLedgerSha256 { get; }

    internal string InitializationEventIdentitySha256 { get; }

    internal string ParameterSeedIdentity { get; }

    internal string? PolicyIdentitySha256 { get; }

    internal string PrngSemanticsId { get; }

    internal IReadOnlyList<NeuronCoordinate> SelectedCoordinates => selectedCoordinates;

    private static ReadOnlyCollection<NeuronCoordinate> CaptureCoordinates(IReadOnlyList<NeuronCoordinate>? source)
    {
        if (source is null)
        {
            throw new OptimizerException("Reset selected coordinates are missing.");
        }

        NeuronCoordinate[] captured = new NeuronCoordinate[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index];
        }

        return Array.AsReadOnly(captured);
    }
}
