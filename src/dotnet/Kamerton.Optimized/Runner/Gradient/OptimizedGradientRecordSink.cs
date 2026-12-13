using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.TensorPack;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Gradient;

/// <summary>
/// Builds a private complete FP32 gradient registry only after the existing streaming reader authenticates every
/// record.
/// </summary>
internal sealed class OptimizedGradientRecordSink(OptimizedParameterRegistry parameters) : ITensorPackStagedRecordSink
{
    private readonly Dictionary<string, (byte[] Bytes, TensorShape Shape)> records = [with(StringComparer.Ordinal)];
    private OptimizedGradientRegistry? result;

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        OptimizedParameterEntry? parameter = parameters.SingleOrDefault(entry =>
            entry.Name.CanonicalName == descriptor.Name
        );
        if (
            parameter is null
            || descriptor.DType != ElementDType.Binary32
            || !parameter.Tensor.Descriptor.Shape.Dimensions.SequenceEqual(descriptor.Dimensions)
        )
        {
            throw new ArgumentException("Gradient record does not match the complete FP32 parameter inventory.");
        }

        TensorShape shape = parameter.Tensor.Descriptor.Shape;
        byte[] payload = new byte[checked((int)shape.ElementCount * sizeof(float))];
        if (descriptor.PayloadByteCount != (ulong)payload.Length || !records.TryAdd(descriptor.Name, (payload, shape)))
        {
            throw new ArgumentException("Gradient payload extent or unique record identity is invalid.");
        }

        MemoryStream destination = new(payload, writable: true);
        destination.SetLength(0);
        return destination;
    }

    public void Commit()
    {
        Dictionary<string, FloatTensor> gradients = [with(StringComparer.Ordinal)];
        foreach ((string name, (byte[] bytes, TensorShape shape)) in records)
        {
            float[] values = new float[checked((int)shape.ElementCount)];
            TensorPackRecordPayload.DecodeBinary32(bytes, values);
            gradients.Add(name, FloatTensor.TakeOwnership(values, shape, name));
        }

        result = OptimizedGradientRegistry.Create(parameters, gradients);
        records.Clear();
    }

    public void Abort()
    {
        records.Clear();
        result = null;
    }

    internal OptimizedGradientRegistry Capture()
    {
        return result ?? throw new InvalidOperationException("Gradient records have not completed authentication.");
    }
}
