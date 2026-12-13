using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Tests.Diagnostic;

internal static class EngineDiagnosticsFacadeTestContext
{
    internal const string ActionSha256 = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    internal const string PolicySha256 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    internal static ConfigurationRecord Configuration()
    {
        return OptimizedKernelTestContext.CreateConfiguration(outputBias: true, intermediateWidth: 3);
    }

    internal static OptimizedParameterRegistry Parameters(ConfigurationRecord configuration)
    {
        return OptimizedGraphTestContext.CreateGraphEngine(configuration).Parameters;
    }

    internal static AdmittedConfiguration Admit(ConfigurationRecord configuration)
    {
        byte[] payload = ConfigurationCodec.Serialize(configuration);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    internal static DiagnosticInspection Inspection(AdmittedConfiguration configuration)
    {
        return DiagnosticInspectionOperation.Inspect(
            new DiagnosticInspectionRequest(
                configuration,
                new EmptyDiagnosticEngineSnapshot(configuration.ConfigurationSha256),
                OptimizerSnapshot: null
            )
        );
    }
}

internal sealed class EngineStateMemoryStage : ITensorPackStagedDestination, IDisposable
{
    private MemoryStream? stage;

    internal byte[] PublishedBytes { get; private set; } = [];

    public void AbortStaging()
    {
        stage?.Dispose();
        stage = null;
    }

    public void Dispose()
    {
        stage?.Dispose();
        stage = null;
        GC.SuppressFinalize(this);
    }

    public Stream OpenStagedSource()
    {
        return new MemoryStream(
            stage?.ToArray() ?? throw new InvalidOperationException("Engine-state stage is absent."),
            writable: false
        );
    }

    public Stream OpenStagingDestination()
    {
        stage = new MemoryStream();
        return stage;
    }

    public void PublishCreateOnce(TensorPackWriteResult result)
    {
        if (PublishedBytes.Length != 0 || stage is null)
        {
            throw new InvalidOperationException("Engine-state stage is not publishable.");
        }

        byte[] candidate = stage.ToArray();
        _ =
            checked((ulong)candidate.LongLength) == result.ByteCount
            && string.Equals(TensorPackCodec.HashTensorPack(candidate), result.Sha256, StringComparison.Ordinal)
                ? true
                : throw new InvalidOperationException("Engine-state staged identity changed.");
        PublishedBytes = candidate;
    }
}

internal sealed class EmptyDiagnosticEngineSnapshot : IReadOnlyDiagnosticEngineSnapshot
{
    internal EmptyDiagnosticEngineSnapshot(string configurationSha256)
    {
        ConfigurationSha256 = configurationSha256;
    }

    public string ConfigurationSha256 { get; }

    public string ParameterGenerationId => OptimizerFacadeTestContext.InitialGeneration;

    public string SnapshotIdentitySha256 => "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    public bool TryGetLayerSignal(
        int layerOrdinal,
        DiagnosticLayerSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        values = null;
        return false;
    }

    public bool TryGetNeuronSignal(
        int blockNumber,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    )
    {
        values = null;
        return false;
    }

    public bool TryGetParameter(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = null;
        return false;
    }

    public bool TryGetParameterGradient(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = null;
        return false;
    }

    public bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values)
    {
        values = null;
        return false;
    }
}

internal sealed class FixedDiagnosticPolicy : IDiagnosticResetPolicy
{
    private readonly IReadOnlyList<NeuronCoordinate> selections;

    internal FixedDiagnosticPolicy(IReadOnlyList<NeuronCoordinate> selections)
    {
        this.selections = selections;
    }

    public string PolicyIdentitySha256 => EngineDiagnosticsFacadeTestContext.PolicySha256;

    public IReadOnlyList<NeuronCoordinate> Select(DiagnosticInspection inspection)
    {
        ArgumentNullException.ThrowIfNull(inspection);
        return selections;
    }
}

internal sealed class MissingCompletedResetSnapshot : IReadOnlyCompletedResetSnapshotSource
{
    public CompletedResetStateSnapshot CaptureAuthenticated()
    {
        return null!;
    }
}

internal sealed class UnexpectedCompletedResetMaterialReplay : ICompletedResetMaterialReplay
{
    public IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request)
    {
        throw new InvalidOperationException("Material replay must not run.");
    }
}

internal sealed class UnexpectedCompletedResetQ8Replay : ICompletedResetQ8Replay
{
    public CompletedResetMomentSnapshot Replay(CompletedResetQ8ReplayRequest request)
    {
        throw new InvalidOperationException("Q8 replay must not run.");
    }
}
