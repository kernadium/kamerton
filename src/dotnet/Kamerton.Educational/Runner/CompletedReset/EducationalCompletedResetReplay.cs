using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Educational.Runner.CompletedReset;

/// <summary>Runner composition for exact PRE/POST sources and independent replay providers.</summary>
internal static class EducationalCompletedResetValidation
{
    internal static CompletedResetValidationRequest CreateRequest(
        AdmittedConfiguration configuration,
        DiagnosticResetPlan resetPlan,
        string expectedActionIdentitySha256,
        EducationalTrainingSnapshot before,
        EducationalTrainingSnapshot after
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(resetPlan);
        ArgumentNullException.ThrowIfNull(expectedActionIdentitySha256);
        ArgumentNullException.ThrowIfNull(before);
        ArgumentNullException.ThrowIfNull(after);
        return new CompletedResetValidationRequest(
            configuration,
            resetPlan,
            expectedActionIdentitySha256,
            new EducationalCompletedResetSnapshotSource(configuration, before),
            new EducationalCompletedResetSnapshotSource(configuration, after),
            new EducationalCompletedResetMaterialReplay(configuration, before.InitializationRecord),
            new EducationalCompletedResetQ8Replay()
        );
    }
}

/// <summary>Independent PRNG replay behind a diagnostics-owned primitive port.</summary>
internal sealed class EducationalCompletedResetMaterialReplay : ICompletedResetMaterialReplay
{
    private readonly AdmittedConfiguration configuration;
    private readonly NeuronResetMaterialProvider materialProvider;
    private readonly ParameterShapePlan parameterPlan;

    internal EducationalCompletedResetMaterialReplay(
        AdmittedConfiguration configuration,
        InitializationRecord initializationRecord
    )
    {
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        materialProvider = new NeuronResetMaterialProvider(
            configuration,
            initializationRecord,
            StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
        );
    }

    public IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        try
        {
            if (
                !string.Equals(request.ConfigurationSha256, configuration.ConfigurationSha256, StringComparison.Ordinal)
            )
            {
                throw new OptimizerException("Completed-reset replay configuration digest mismatch.");
            }

            NeuronResetSelection[] selections = new NeuronResetSelection[request.SelectedSlices.Count];
            for (int index = 0; index < selections.Length; index++)
            {
                CompletedResetEventSliceSnapshot slice = request.SelectedSlices[index];
                selections[index] = new NeuronResetSelection(
                    slice.BlockNumber,
                    slice.IntermediateIndex,
                    slice.UpdateCohortOrdinal,
                    slice.ResetGeneration
                );
            }

            OptimizerParameterGenerationId generation = OptimizerParameterGenerationId.Parse(
                request.CurrentParameterGenerationId
            );
            NeuronResetMaterialRequest materialRequest = new(
                NeuronResetMaterialContract.ConfigurationIdentity,
                request.ConfigurationSha256,
                generation,
                request.ParameterSeed,
                request.InitializationIdentitySha256,
                selections,
                NeuronResetMaterialContract.PrngSemanticsId
            );
            NeuronResetMaterialResult materialResult = materialProvider.Materialize(materialRequest)
                ?? throw new OptimizerException("Reset-material provider returned no replay result.");
            IReadOnlyList<AuthenticatedNeuronResetSlice> authenticated =
                ResetSliceAuthentication.AuthenticateAndDecodeResult(
                    parameterPlan,
                    generation,
                    materialRequest,
                    materialResult
                );
            return Capture(request.SelectedSlices, authenticated);
        }
        catch (DiagnosticException)
        {
            throw;
        }
        catch (Exception error) when (error is OptimizerException or OverflowException or ArgumentException)
        {
            throw new DiagnosticException(
                CompletedResetValidationRule.MaterialReplay,
                "Completed-reset PRNG replay failed authentication.",
                error
            );
        }
    }

    private static CompletedResetMaterialSlice[] Capture(
        IReadOnlyList<CompletedResetEventSliceSnapshot> eventSlices,
        IReadOnlyList<AuthenticatedNeuronResetSlice> authenticated
    )
    {
        CompletedResetMaterialSlice[] captured = new CompletedResetMaterialSlice[authenticated.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            CompletedResetEventSliceSnapshot eventSlice = eventSlices[index];
            AuthenticatedNeuronResetSlice material = authenticated[index];
            captured[index] = new CompletedResetMaterialSlice(
                eventSlice,
                EducationalCompletedResetSnapshotSource.CaptureBinary32(material.UpProjectionRow),
                EducationalCompletedResetSnapshotSource.CaptureBinary32(material.GateProjectionRow),
                EducationalCompletedResetSnapshotSource.CaptureBinary32(material.DownProjectionColumn),
                eventSlice.UpProjectionRowSha256,
                eventSlice.GateProjectionRowSha256,
                eventSlice.DownProjectionColumnSha256
            );
        }

        return captured;
    }
}

/// <summary>Exact q8 touched-block replay behind a diagnostics-owned primitive port.</summary>
internal sealed class EducationalCompletedResetQ8Replay : ICompletedResetQ8Replay
{
    public CompletedResetMomentSnapshot Replay(CompletedResetQ8ReplayRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        try
        {
            CompletedResetBytePayload sourceCodes = request.Before.Codes
                ?? throw new OptimizerException("Q8 replay codes are missing.");
            CompletedResetBinary32Payload sourceScales = request.Before.Scales
                ?? throw new OptimizerException("Q8 replay scales are missing.");
            byte[] codes = Copy(sourceCodes.Bytes);
            float[] scales = Decode(sourceScales.Bits);
            bool[] selected = Copy(request.SelectedElements);
            OptimizerMomentKind momentKind = request.MomentKind switch
            {
                CompletedResetMomentKind.First => OptimizerMomentKind.First,
                CompletedResetMomentKind.Second => OptimizerMomentKind.Second,
                _ => throw new OptimizerException("Q8 replay moment kind is invalid."),
            };
            BlockwiseQ8MomentStorage source = BlockwiseQ8MomentStorage.CreateAuthenticated(
                request.Parameter,
                momentKind,
                codes,
                scales
            );
            ReplaySelectedBlocks(source, selected, momentKind, codes, scales);
            return new CompletedResetMomentSnapshot(
                "blockwise_q8",
                Binary32: null,
                EducationalCompletedResetSnapshotSource.CaptureBytes(codes),
                EducationalCompletedResetSnapshotSource.CaptureBinary32(scales)
            );
        }
        catch (DiagnosticException)
        {
            throw;
        }
        catch (Exception error) when (error is OptimizerException or ArgumentException or OverflowException)
        {
            throw new DiagnosticException(
                CompletedResetValidationRule.Q8MomentReplay,
                "Completed-reset q8 replay failed admission.",
                error
            );
        }
    }

    private static void ReplaySelectedBlocks(
        BlockwiseQ8MomentStorage source,
        ReadOnlySpan<bool> selected,
        OptimizerMomentKind momentKind,
        byte[] codes,
        float[] scales
    )
    {
        int blockSize = checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
        float[] scratch = new float[blockSize];
        for (int blockNumber = 0; blockNumber < scales.Length; blockNumber++)
        {
            int start = checked(blockNumber * blockSize);
            int length = Math.Min(blockSize, codes.Length - start);
            if (!ContainsSelection(selected, start, length))
            {
                continue;
            }

            Span<float> logical = scratch.AsSpan(0, length);
            OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(source, blockNumber, logical);
            for (int offset = 0; offset < length; offset++)
            {
                if (selected[start + offset])
                {
                    logical[offset] = 0.0F;
                }
            }

            scales[blockNumber] = OptimizerQ8MomentCodec.EncodeBlock(momentKind, logical, codes.AsSpan(start, length));
        }
    }

    private static bool ContainsSelection(ReadOnlySpan<bool> selected, int start, int length)
    {
        for (int offset = 0; offset < length; offset++)
        {
            if (selected[start + offset])
            {
                return true;
            }
        }

        return false;
    }

    private static byte[] Copy(IReadOnlyList<byte> source)
    {
        byte[] captured = new byte[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index];
        }

        return captured;
    }

    private static bool[] Copy(IReadOnlyList<bool> source)
    {
        bool[] captured = new bool[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index];
        }

        return captured;
    }

    private static float[] Decode(IReadOnlyList<int> source)
    {
        float[] captured = new float[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = BitConverter.Int32BitsToSingle(source[index]);
        }

        return captured;
    }
}
