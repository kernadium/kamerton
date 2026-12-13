using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Runner.Graph;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>Immutable original-source phase identities, independent of verb, path and execution rounding.</summary>
internal sealed record OptimizerPhaseIdentity
{
    internal OptimizerPhaseIdentity(
        string configurationSha256,
        JsonElement input,
        JsonElement target,
        JsonElement? freezeSelection = null
    )
    {
        ConfigurationSha256 = configurationSha256;
        Input = input.Clone();
        Target = target.Clone();
        FreezeSelection = freezeSelection?.Clone();
    }

    internal string ConfigurationSha256 { get; }
    internal JsonElement Input { get; }
    internal JsonElement Target { get; }
    internal JsonElement? FreezeSelection { get; }

    internal static JsonElement CaptureSource(string name, TensorView source)
    {
        // Serialization observes logical original storage; it does not materialize a compute tensor or round values.
        if (source.ElementDType is not (ElementDType.Binary32 or ElementDType.Unsigned32))
        {
            throw new ArgumentException(
                "Native training phase identities require original FP32 input/MSE target or UINT32 classes."
            );
        }

        byte[] payload = new byte[checked((int)source.Shape.ElementCount * sizeof(uint))];
        ulong[] indices = new ulong[source.Shape.Rank];
        for (int element = 0; element < payload.Length / sizeof(uint); element++)
        {
            uint bits =
                source.ElementDType == ElementDType.Binary32
                    ? BitConverter.SingleToUInt32Bits(source.ReadValue<float>(indices))
                    : source.ReadValue<uint>(indices);
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(element * sizeof(uint), sizeof(uint)), bits);
            NumericKernelTensor.AdvanceLogicalIndex(source.Shape, indices);
        }

        TensorPackWriteResult identity = SnapshotTensorArtifacts.ComputeIdentity([
            new TensorPackRecord(name, source.ElementDType, source.Shape.Dimensions, payload),
        ]);
        return GraphSnapshotBinding.ContentIdentity(
            new ArtifactReference(
                name,
                ForwardRequestContract.TensorPackContract,
                ForwardRequestContract.TensorPackMediaType,
                name,
                identity.ByteCount.ToString(CultureInfo.InvariantCulture),
                identity.Sha256
            )
        );
    }
}
