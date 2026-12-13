using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Tests.Optimizer;

internal static class OptimizerFacadeTestContext
{
    internal const string ActionSha256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    internal const string ConfigurationSha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    internal const string InitialGeneration = "1111111111111111111111111111111111111111111111111111111111111111";
    internal const string InitializationSha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    internal const string NextGeneration = "2222222222222222222222222222222222222222222222222222222222222222";

    internal static ModelConfiguration Model(
        int inputWidth = 2,
        int modelWidth = 2,
        int intermediateWidth = 3,
        bool outputBias = false
    )
    {
        return new ModelConfiguration(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount: 1,
            outputWidth: 2,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }

    internal static int Bits(float value)
    {
        return BitConverter.SingleToInt32Bits(value);
    }

    internal static int Find(ParameterShapePlan plan, GraphParameterRole role)
    {
        for (int index = 0; index < plan.Count; index++)
        {
            if (plan[index].GraphRole == role)
            {
                return index;
            }
        }

        throw new InvalidOperationException("Test parameter role is missing.");
    }

    internal static ModelConfiguration HybridModel()
    {
        return new ModelConfiguration(
            inputWidth: 2048,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
    }

    internal static OptimizerConfiguration Optimizer()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.AdamW32,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    internal static OptimizerConfiguration HybridOptimizer()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    internal static NeuronResetRequest ResetRequest(
        ParameterShapePlan parameterPlan,
        OptimizerTestParameterSource source,
        OptimizerState state,
        string configurationSha256
    )
    {
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(InitializationSha256);
        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, ledger);
        return new NeuronResetRequest(
            source,
            state,
            NeuronResetMaterialContract.ConfigurationIdentity,
            configurationSha256,
            source.GenerationId,
            "0x0000000000000123",
            [new NeuronCoordinate(0, 0)],
            ledgerPayload,
            NeuronResetGenerationLedgerCodec.Hash(ledgerPayload),
            InitializationSha256,
            ActionSha256,
            policyIdentitySha256: null,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }
}

internal sealed class OptimizerTestParameterSource : IOptimizerParameterSource
{
    private readonly ParameterShapePlan parameterPlan;
    private readonly float[][] values;

    internal OptimizerTestParameterSource(ParameterShapePlan parameterPlan, string generation, float initialValue)
        : this(parameterPlan, generation, CreateValues(parameterPlan, initialValue)) { }

    internal OptimizerTestParameterSource(ParameterShapePlan parameterPlan, string generation, float[][] values)
    {
        this.parameterPlan = parameterPlan;
        GenerationId = OptimizerParameterGenerationId.Parse(generation);
        this.values = Capture(values);
    }

    public int Count => parameterPlan.Count;

    public OptimizerParameterGenerationId GenerationId { get; }

    internal float GetValue(int parameterIndex, int elementIndex)
    {
        return values[parameterIndex][elementIndex];
    }

    internal float[][] Snapshot()
    {
        return Capture(values);
    }

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        ParameterShapeDescriptor descriptor = parameterPlan[index];
        return new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape);
    }

    public void CopyParameterBlock(int index, ulong elementOffset, Span<float> destination)
    {
        int offset = checked((int)elementOffset);
        values[index].AsSpan(offset, destination.Length).CopyTo(destination);
    }

    private static float[][] CreateValues(ParameterShapePlan parameterPlan, float initialValue)
    {
        float[][] created = new float[parameterPlan.Count][];
        for (int index = 0; index < created.Length; index++)
        {
            created[index] = new float[checked((int)parameterPlan[index].Shape.ElementCount)];
            Array.Fill(created[index], initialValue);
        }

        return created;
    }

    private static float[][] Capture(float[][] source)
    {
        float[][] captured = new float[source.Length][];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = (float[])source[index].Clone();
        }

        return captured;
    }
}

internal sealed class OptimizerTestGradientSource : IOptimizerGradientSource
{
    private readonly ulong gradientElement;
    private readonly ParameterShapePlan parameterPlan;

    internal OptimizerTestGradientSource(
        ParameterShapePlan parameterPlan,
        OptimizerParameterGenerationId sourceGeneration,
        ulong gradientElement = 0
    )
    {
        this.parameterPlan = parameterPlan;
        this.gradientElement = gradientElement;
        SourceParameterGenerationId = sourceGeneration;
    }

    public int Count => parameterPlan.Count;

    public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        ParameterShapeDescriptor descriptor = parameterPlan[index];
        return new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape);
    }

    public void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
    {
        destination.Clear();
        ulong blockEnd = checked(elementOffset + (ulong)destination.Length);
        if (index == 0 && gradientElement >= elementOffset && gradientElement < blockEnd)
        {
            destination[checked((int)(gradientElement - elementOffset))] = 0.5F;
        }
    }
}

internal sealed class OptimizerTestParameterTransaction : IOptimizerParameterUpdateTransaction
{
    private readonly ParameterShapePlan parameterPlan;
    private readonly float[][] candidateValues;

    internal OptimizerTestParameterTransaction(ParameterShapePlan parameterPlan, OptimizerTestParameterSource source)
    {
        this.parameterPlan = parameterPlan;
        SourceParameterGenerationId = source.GenerationId;
        candidateValues = source.Snapshot();
    }

    public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    internal int WriteCount { get; private set; }

    public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
    {
        WriteCount++;
        int offset = checked((int)elementOffset);
        values.CopyTo(candidateValues[parameterIndex].AsSpan(offset, values.Length));
    }

    public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
    {
        return new OptimizerTestParameterSource(
            parameterPlan,
            resetGeneration?.Value ?? OptimizerFacadeTestContext.NextGeneration,
            candidateValues
        );
    }
}

internal sealed class OptimizerUnexpectedResetProvider : INeuronResetMaterialProvider
{
    internal int CallCount { get; private set; }

    public NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request)
    {
        CallCount++;
        throw new InvalidOperationException("Reset material must not be requested.");
    }
}

internal sealed class OptimizerTestResetProvider : INeuronResetMaterialProvider
{
    private readonly ParameterShapePlan parameterPlan;

    internal OptimizerTestResetProvider(ParameterShapePlan parameterPlan)
    {
        this.parameterPlan = parameterPlan;
    }

    internal int CallCount { get; private set; }

    internal NeuronResetMaterialResult? LastResult { get; private set; }

    public NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request)
    {
        CallCount++;
        NeuronResetSliceMaterial[] slices = new NeuronResetSliceMaterial[request.Selections.Count];
        for (int index = 0; index < slices.Length; index++)
        {
            NeuronResetSelection selection = request.Selections[index];
            slices[index] = new NeuronResetSliceMaterial(
                selection,
                Tensor(selection, GraphParameterRole.BlockUpProjectionWeight, 100.0F),
                Tensor(selection, GraphParameterRole.BlockGateProjectionWeight, 200.0F),
                Tensor(selection, GraphParameterRole.BlockDownProjectionWeight, 300.0F)
            );
        }

        LastResult = new NeuronResetMaterialResult(
            request,
            NeuronResetMaterialContract.ProviderIdentity,
            request.ParameterSeedIdentity,
            NeuronResetMaterialContract.RouteIdentity,
            request.InitializationLineageIdentitySha256,
            slices
        );
        return LastResult;
    }

    private NeuronResetTensorMaterial Tensor(NeuronResetSelection selection, GraphParameterRole role, float firstValue)
    {
        ParameterShapeDescriptor descriptor = Find(selection.BlockNumber, role);
        NeuronResetTensorAxis axis =
            role == GraphParameterRole.BlockDownProjectionWeight
                ? NeuronResetTensorAxis.Column
                : NeuronResetTensorAxis.Row;
        int length = checked((int)(axis == NeuronResetTensorAxis.Row ? descriptor.Shape[1] : descriptor.Shape[0]));
        byte[] payload = new byte[checked(length * sizeof(float))];
        for (int index = 0; index < length; index++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(
                payload.AsSpan(index * sizeof(float), sizeof(float)),
                BitConverter.SingleToInt32Bits(firstValue + index)
            );
        }

        return new NeuronResetTensorMaterial(
            descriptor.Name.CanonicalName,
            axis,
            selection.IntermediateIndex,
            checked((ulong)length),
            checked((ulong)length),
            payload,
            Convert.ToHexStringLower(SHA256.HashData(payload))
        );
    }

    private ParameterShapeDescriptor Find(int blockNumber, GraphParameterRole role)
    {
        for (int index = 0; index < parameterPlan.Count; index++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[index];
            if (descriptor.BlockOrdinal == blockNumber && descriptor.GraphRole == role)
            {
                return descriptor;
            }
        }

        throw new InvalidOperationException("Reset test provider could not bind a projection.");
    }
}
