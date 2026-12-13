using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Parameter;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.AdamW;

/// <summary>The debugger walks the actual tensor/neuron position and its before/after scalar values.</summary>
public sealed class OptimizerWeightPositionTests
{
    /// <summary>Up/gate rows and down columns name the same intermediate neuron without layout changes.</summary>
    /// <param name="role">The parameter role in block one.</param>
    /// <param name="element">The flat stored position.</param>
    /// <param name="row">The expected tensor row.</param>
    /// <param name="column">The expected tensor column.</param>
    [Theory]
    [InlineData((int)GraphParameterRole.BlockUpProjectionWeight, 7UL, 2UL, 1UL, Label = "up-row-neuron")]
    [InlineData((int)GraphParameterRole.BlockGateProjectionWeight, 7UL, 2UL, 1UL, Label = "gate-row-neuron")]
    [InlineData((int)GraphParameterRole.BlockDownProjectionWeight, 6UL, 1UL, 2UL, Label = "down-column-neuron")]
    public void ShouldExposeTheStoredPositionWhenAnAdmittedWeightIsUpdated(
        int role,
        ulong element,
        ulong row,
        ulong column
    )
    {
        // Given: One actual descriptor and immutable source generation, not a rewritten per-neuron tensor.
        ParameterShapePlan plan = ParameterShapePlan.Create(new ModelConfiguration(2, 3, 4, 2, 2, true, 1e-6));
        ParameterShapeDescriptor descriptor = plan[plan.BlockParameterIndex(1, (GraphParameterRole)role)];
        OptimizerParameterGenerationId generation = OptimizerParameterGenerationId.Parse(new string('a', 64));
        AdamWElement before = new(0.5F, 0.25F, 0.01F, 0.001F);
        AdamWElementUpdate after = new(0.4F, 0.02F, 0.002F);
        // When: The streaming update names its position beside the existing law's before/after values.
        OptimizerWeightUpdate update = new(
            OptimizerWeightPosition.ForAdmittedElement(descriptor, generation, element),
            before,
            after
        );
        // Then: Tensor, generation, neuron and position remain available without granting publication authority.
        Assert.Equal(descriptor.Name, update.Position.Tensor);
        Assert.Equal(generation, update.Position.SourceGeneration);
        Assert.Equal(new NeuronCoordinate(1, 2), update.Position.Neuron);
        Assert.Equal(element, update.Position.ElementNumber);
        Assert.Equal(row, update.Position.TensorRow);
        Assert.Equal(column, update.Position.TensorColumn);
        Assert.Equal(before, update.Before);
        Assert.Equal(after, update.After);
    }
}
