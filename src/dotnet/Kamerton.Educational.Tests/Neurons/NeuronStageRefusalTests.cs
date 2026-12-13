using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Graph;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Neurons;

/// <summary>Pins stage ordering where fusing a neuron's stages would report a different first refusal.</summary>
public sealed class WhenANeuronStageCannotBeStored
{
    /// <summary>Verifies all up projections precede the first gate projection and gated activation.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-up-before-activation")]
    [InlineData(true, Label = "bf16-up-before-activation")]
    public void ShouldRefuseTheSameFirstStoreWhenALaterNeuronUpProjectionAndAnEarlierActivationOverflow(bool bfloat16)
    {
        // Given: Neuron zero's activation would overflow, but neuron one's up projection must fail first.
        ModelConfiguration configuration = new(1, 1, 2, 1, 1, false, 1.0);
        Dictionary<string, TensorView> values = [with(StringComparer.Ordinal)];
        foreach (ParameterRegistryEntry entry in EducationalGraphTestFixture.MasterParameters(configuration))
        {
            values.Add(entry.Name.CanonicalName, entry.Tensor);
        }

        values["blocks.00000000.normalization_scale"] = EducationalGraphTestFixture.Binary32([2], [1]);
        values["blocks.00000000.up_projection.weight"] = EducationalGraphTestFixture.Binary32(
            [1.0E20F, 3.0E38F],
            [2, 1]
        );
        values["blocks.00000000.gate_projection.weight"] = EducationalGraphTestFixture.Binary32([1.0E20F, 1], [2, 1]);
        ParameterRegistry master = ParameterRegistry.Capture(configuration, values);
        ValidatedExecutionConfiguration execution = EducationalExecutionTestContext.Profile(bfloat16);
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );
        TensorView input = EducationalGraphTestFixture.Binary32([1], [1, 1]);
        WorkloadConfiguration workload = EducationalGraphTestFixture.Workload();

        // When: Both the original whole-layer path and neuron path attempt the same stored graph.
        NonFiniteException expected = Assert.Throws<NonFiniteException>(() =>
            WholeLayerGraphForward.Execute(configuration, workload, compute, input, "overflow-order", execution)
        );
        NonFiniteException actual = Assert.Throws<NonFiniteException>(() =>
            GraphForward.Execute(configuration, workload, compute, input, "overflow-order", execution)
        );

        // Then: Neither path gets as far as neuron zero's compound activation store.
        Assert.Equal("Matrix multiplication result must be finite.", expected.Message);
        Assert.Equal(expected.Message, actual.Message);
    }
}
