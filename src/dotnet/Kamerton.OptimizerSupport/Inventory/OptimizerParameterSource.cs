using System;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Inventory;

/// <summary>
/// Distinct parameter lineage over the shared mechanical inventory, never interchangeable with the other port.
/// </summary>
internal sealed class OptimizerParameterInventory
    : IOptimizerParameterBlockReader,
        IOptimizerEngineInventory<ParameterShapePlan, OptimizerParameterInventory>
{
    private readonly OptimizerTensorInventory inventory;

    private OptimizerParameterInventory(OptimizerTensorInventory inventory)
    {
        this.inventory = inventory;
    }

    public OptimizerParameterGenerationId GenerationId => inventory.GenerationId;

    public static OptimizerParameterInventory Authenticate(
        ParameterShapePlan parameterPlan,
        IOptimizerParameterSource source
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(source);
        ParameterTensorPort port = new(source);
        return new OptimizerParameterInventory(OptimizerTensorInventory.Authenticate(parameterPlan, port));
    }

    public void CopyParameterBlock(int parameterIndex, ulong elementOffset, Span<float> destination)
    {
        inventory.CopyBlock(parameterIndex, elementOffset, destination);
    }

    public void RequireUnchanged()
    {
        inventory.RequireUnchanged();
    }

    private sealed class ParameterTensorPort(IOptimizerParameterSource source) : IOptimizerTensorPort
    {
        public OptimizerTensorLabels Labels => OptimizerTensorLabels.Parameter;

        public int Count => source.Count;

        public OptimizerParameterGenerationId GenerationId => source.GenerationId;

        public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
        {
            return source.GetDescriptor(index);
        }

        public void CopyBlock(int index, ulong offset, Span<float> destination)
        {
            source.CopyParameterBlock(index, offset, destination);
        }
    }
}
