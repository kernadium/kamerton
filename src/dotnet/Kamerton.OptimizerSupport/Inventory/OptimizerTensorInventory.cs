using System;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.OptimizerSupport.Inventory;

/// <summary>One closed diagnostic vocabulary; labels never choose parameter/gradient behavior.</summary>
internal sealed class OptimizerTensorLabels
{
    private OptimizerTensorLabels(string role, string missingGeneration, string validationBuffer)
    {
        Role = role;
        MissingGeneration = missingGeneration;
        ValidationBuffer = validationBuffer;
    }

    internal static OptimizerTensorLabels Parameter { get; } =
        new("Parameter", "Parameter source generation identity is missing.", "parameter validation buffer");
    internal static OptimizerTensorLabels Gradient { get; } =
        new("Gradient", "Gradient source parameter generation identity is missing.", "gradient validation buffer");
    internal string Role { get; }
    internal string MissingGeneration { get; }
    internal string ValidationBuffer { get; }
}

/// <summary>Named read-access seam for one parameter or gradient tensor inventory.</summary>
internal interface IOptimizerTensorPort
{
    OptimizerTensorLabels Labels { get; }
    int Count { get; }
    OptimizerParameterGenerationId GenerationId { get; }
    OptimizerRegistryEntryDescriptor GetDescriptor(int index);
    void CopyBlock(int index, ulong offset, Span<float> destination);
}

/// <summary>
/// One inventory implementation, preserving each typed port's exact refusal roles and validation order.
/// </summary>
internal sealed class OptimizerTensorInventory
{
    private const int ValidationBlockSize = 1024;
    private readonly IOptimizerTensorPort port;
    private readonly int count;

    private OptimizerTensorInventory(IOptimizerTensorPort port, OptimizerParameterGenerationId generation, int count)
    {
        this.port = port;
        GenerationId = generation;
        this.count = count;
    }

    internal OptimizerParameterGenerationId GenerationId { get; }

    internal static OptimizerTensorInventory Authenticate(ParameterShapePlan parameterPlan, IOptimizerTensorPort port)
    {
        int count = port.Count;
        if (count != parameterPlan.Count)
        {
            throw new OptimizerException(
                $"{port.Labels.Role} source count does not match the configuration-owned plan."
            );
        }

        OptimizerParameterGenerationId generation = RequireGeneration(port);
        float[] scratch = OptimizerArrayAllocation.Allocate<float>(ValidationBlockSize, port.Labels.ValidationBuffer);
        for (int index = 0; index < parameterPlan.Count; index++)
        {
            ParameterShapeDescriptor expected = parameterPlan[index];
            OptimizerRegistryEntryDescriptor observed = port.GetDescriptor(index)
                ?? throw new OptimizerException($"{port.Labels.Role} source descriptor is missing.");
            RequireDescriptor(expected, observed, port.Labels.Role);
            RequireValues(port, index, expected.Shape.ElementCount, scratch);
        }

        OptimizerParameterGenerationId final = RequireGeneration(port);
        if (port.Count != count || !generation.Equals(final))
        {
            throw new OptimizerException(
                $"{port.Labels.Role} source changed while its generation was being authenticated."
            );
        }

        return new OptimizerTensorInventory(port, generation, count);
    }

    internal void CopyBlock(int parameterIndex, ulong elementOffset, Span<float> destination)
    {
        port.CopyBlock(parameterIndex, elementOffset, destination);
    }

    internal void RequireUnchanged()
    {
        OptimizerParameterGenerationId observed = RequireGeneration(port);
        if (port.Count != count || !GenerationId.Equals(observed))
        {
            throw new OptimizerException($"{port.Labels.Role} source changed after its generation was authenticated.");
        }
    }

    private static OptimizerParameterGenerationId RequireGeneration(IOptimizerTensorPort port)
    {
        return port.GenerationId ?? throw new OptimizerException(port.Labels.MissingGeneration);
    }

    private static void RequireDescriptor(
        ParameterShapeDescriptor expected,
        OptimizerRegistryEntryDescriptor observed,
        string role
    )
    {
        if (
            !string.Equals(expected.Name.CanonicalName, observed.Name.CanonicalName, StringComparison.Ordinal)
            || !expected.Shape.Equals(observed.Shape)
        )
        {
            throw new OptimizerException($"{role} source name, order, or shape does not match the plan.");
        }
    }

    private static void RequireValues(IOptimizerTensorPort port, int index, ulong elementCount, float[] scratch)
    {
        for (ulong offset = 0; offset < elementCount; )
        {
            int count = checked((int)Math.Min((ulong)scratch.Length, elementCount - offset));
            Span<float> block = scratch.AsSpan(0, count);
            block.Fill(float.NaN);
            port.CopyBlock(index, offset, block);
            foreach (float value in block)
            {
                DataTypeOperations.ValidateFinite(value, port.Labels.Role + " source value");
            }

            offset = checked(offset + (ulong)count);
        }
    }
}
