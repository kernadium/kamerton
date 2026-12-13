using System;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Inventory;

/// <summary>
/// Distinct gradient lineage over the shared mechanical inventory, never interchangeable with the other port.
/// </summary>
internal sealed class OptimizerGradientInventory : IOptimizerGradientBlockReader
{
    private readonly OptimizerTensorInventory inventory;

    private OptimizerGradientInventory(OptimizerTensorInventory inventory)
    {
        this.inventory = inventory;
    }

    internal OptimizerParameterGenerationId SourceParameterGenerationId => inventory.GenerationId;

    internal static OptimizerGradientInventory Authenticate(
        ParameterShapePlan parameterPlan,
        IOptimizerGradientSource source
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(source);
        GradientTensorPort port = new(source);
        return new OptimizerGradientInventory(OptimizerTensorInventory.Authenticate(parameterPlan, port));
    }

    public void CopyGradientBlock(int parameterIndex, ulong elementOffset, Span<float> destination)
    {
        inventory.CopyBlock(parameterIndex, elementOffset, destination);
    }

    internal void RequireUnchanged()
    {
        inventory.RequireUnchanged();
    }

    private sealed class GradientTensorPort(IOptimizerGradientSource source) : IOptimizerTensorPort
    {
        public OptimizerTensorLabels Labels => OptimizerTensorLabels.Gradient;

        public int Count => source.Count;

        public OptimizerParameterGenerationId GenerationId => source.SourceParameterGenerationId;

        public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
        {
            return source.GetDescriptor(index);
        }

        public void CopyBlock(int index, ulong offset, Span<float> destination)
        {
            source.CopyGradientBlock(index, offset, destination);
        }
    }
}
