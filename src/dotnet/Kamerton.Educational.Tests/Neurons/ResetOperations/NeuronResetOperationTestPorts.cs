using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Tests.Neurons.ResetOperations;

internal sealed class DeterministicNeuronResetMaterialProvider : INeuronResetMaterialProvider
{
    private readonly ParameterShapePlan plan;

    internal DeterministicNeuronResetMaterialProvider(ParameterShapePlan plan)
    {
        this.plan = plan;
    }

    internal int CallCount { get; private set; }

    public NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        CallCount++;
        NeuronResetSliceMaterial[] slices = new NeuronResetSliceMaterial[request.Selections.Count];
        for (int index = 0; index < slices.Length; index++)
        {
            NeuronResetSelection selection = request.Selections[index];
            slices[index] = new NeuronResetSliceMaterial(
                selection,
                Tensor(selection, ResetTestSliceKind.Up),
                Tensor(selection, ResetTestSliceKind.Gate),
                Tensor(selection, ResetTestSliceKind.Down)
            );
        }

        return new NeuronResetMaterialResult(
            request,
            NeuronResetMaterialContract.ProviderIdentity,
            request.ParameterSeedIdentity,
            NeuronResetMaterialContract.RouteIdentity,
            request.InitializationLineageIdentitySha256,
            slices
        );
    }

    private NeuronResetTensorMaterial Tensor(NeuronResetSelection selection, ResetTestSliceKind kind)
    {
        GraphParameterRole role = kind switch
        {
            ResetTestSliceKind.Up => GraphParameterRole.BlockUpProjectionWeight,
            ResetTestSliceKind.Gate => GraphParameterRole.BlockGateProjectionWeight,
            ResetTestSliceKind.Down => GraphParameterRole.BlockDownProjectionWeight,
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        ParameterShapeDescriptor descriptor = Find(selection.BlockNumber, role);
        NeuronResetTensorAxis axis =
            kind == ResetTestSliceKind.Down ? NeuronResetTensorAxis.Column : NeuronResetTensorAxis.Row;
        int length = checked((int)(axis == NeuronResetTensorAxis.Row ? descriptor.Shape[1] : descriptor.Shape[0]));
        float[] values = NeuronResetOperationTestData.SliceValues(selection, kind, length);
        byte[] payload = new byte[checked(values.Length * sizeof(float))];
        for (int index = 0; index < values.Length; index++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(
                payload.AsSpan(index * sizeof(float), sizeof(float)),
                BitConverter.SingleToInt32Bits(values[index])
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
        for (int index = 0; index < plan.Count; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            if (descriptor.BlockOrdinal == blockNumber && descriptor.GraphRole == role)
            {
                return descriptor;
            }
        }

        throw new InvalidOperationException("Reset test provider could not bind a projection.");
    }
}

internal sealed class LateFailingNeuronResetTransaction : IOptimizerParameterUpdateTransaction
{
    private readonly OptimizerParameterUpdateTransactionAdapter inner;
    private readonly ParameterRegistry source;
    private readonly string failureMode;

    internal LateFailingNeuronResetTransaction(ParameterRegistry source, string failureMode)
    {
        this.source = source;
        this.failureMode = failureMode;
        inner = new OptimizerParameterUpdateTransactionAdapter(source);
    }

    internal int WriteCount { get; private set; }

    OptimizerParameterGenerationId IOptimizerParameterUpdateTransaction.SourceParameterGenerationId =>
        ((IOptimizerParameterUpdateTransaction)inner).SourceParameterGenerationId;

    IOptimizerParameterSource IOptimizerParameterUpdateTransaction.Complete(
        OptimizerParameterGenerationId? resetGeneration
    )
    {
        _ = ((IOptimizerParameterUpdateTransaction)inner).Complete(resetGeneration);
        return failureMode switch
        {
            "throw-on-complete" => throw new OptimizerException("Injected late completion failure."),
            "unchanged-generation" => new OptimizerParameterSourceAdapter(source),
            _ => throw new InvalidOperationException("Unknown injected reset completion failure mode."),
        };
    }

    void IOptimizerParameterBlockWriter.WriteParameterBlock(
        int parameterIndex,
        ulong elementOffset,
        ReadOnlySpan<float> values
    )
    {
        WriteCount++;
        ((IOptimizerParameterUpdateTransaction)inner).WriteParameterBlock(parameterIndex, elementOffset, values);
    }
}
