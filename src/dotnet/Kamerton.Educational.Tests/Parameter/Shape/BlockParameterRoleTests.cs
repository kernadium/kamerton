using System;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Parameter.Shape;

/// <summary>Named block lookups resolve the declared role and refuse unrelated roles or coordinates.</summary>
public sealed class BlockParameterRoleTests
{
    /// <summary>Each named lookup retains the exact GRAPH-001 role and block ownership.</summary>
    /// <param name="block">Each block coordinate in the declared plan.</param>
    /// <param name="roleValue">One of the four declared block roles.</param>
    [Theory]
    [InlineData(0, (int)GraphParameterRole.BlockNormalizationScale, Label = "first-normalization")]
    [InlineData(0, (int)GraphParameterRole.BlockUpProjectionWeight, Label = "first-up")]
    [InlineData(0, (int)GraphParameterRole.BlockGateProjectionWeight, Label = "first-gate")]
    [InlineData(0, (int)GraphParameterRole.BlockDownProjectionWeight, Label = "first-down")]
    [InlineData(1, (int)GraphParameterRole.BlockNormalizationScale, Label = "last-normalization")]
    [InlineData(1, (int)GraphParameterRole.BlockUpProjectionWeight, Label = "last-up")]
    [InlineData(1, (int)GraphParameterRole.BlockGateProjectionWeight, Label = "last-gate")]
    [InlineData(1, (int)GraphParameterRole.BlockDownProjectionWeight, Label = "last-down")]
    public void ShouldResolveDeclaredRoleWhenABlockParameterIsLookedUp(int block, int roleValue)
    {
        GraphParameterRole role = (GraphParameterRole)roleValue;
        // Given: a two-block plan.
        ParameterShapePlan plan = ParameterShapePlan.Create(ParameterShapePlanTestData.Configuration(2, false));
        // When: each named role is resolved across every block of the plan.
        ParameterShapeDescriptor descriptor = plan[plan.BlockParameterIndex(block, role)];
        // Then: it owns exactly that role and block rather than a positional neighbor.
        Assert.Equal(role, descriptor.GraphRole);
        Assert.Equal(block, descriptor.BlockOrdinal);
    }

    /// <summary>Non-block roles and out-of-range block coordinates cannot become positional indices.</summary>
    /// <param name="block">The requested block coordinate.</param>
    /// <param name="roleValue">The requested role.</param>
    [Theory]
    [InlineData(-1, (int)GraphParameterRole.BlockUpProjectionWeight, Label = "negative-block")]
    [InlineData(2, (int)GraphParameterRole.BlockUpProjectionWeight, Label = "past-last-block")]
    [InlineData(0, (int)GraphParameterRole.InputProjectionWeight, Label = "non-block-role")]
    [InlineData(0, int.MaxValue, Label = "undeclared-role")]
    public void ShouldRefuseUnownedRoleWhenABlockLookupHasInvalidCoordinates(int block, int roleValue)
    {
        GraphParameterRole role = (GraphParameterRole)roleValue;
        // Given: a two-block plan and one invalid coordinate or role.
        ParameterShapePlan plan = ParameterShapePlan.Create(ParameterShapePlanTestData.Configuration(2, false));
        // When: the invalid request attempts the named lookup.
        // Then: it refuses before an optimizer or neuron can use another role's storage.
        Assert.Throws<ArgumentOutOfRangeException>(() => plan.BlockParameterIndex(block, role));
    }
}
