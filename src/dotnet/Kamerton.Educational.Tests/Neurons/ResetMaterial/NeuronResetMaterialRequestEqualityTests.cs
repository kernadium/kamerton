using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetMaterial;

/// <summary>Verifies structural identity for reset-material requests.</summary>
public sealed class NeuronResetMaterialRequestEqualityTests
{
    /// <summary>Verifies independent request captures compare by complete value.</summary>
    [Fact]
    public void ShouldCompareEqualWhenEveryAuthorityAndSelectionMatches()
    {
        // Given: Two independently captured requests with identical values.
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialRequest left = context.CreateRequest();
        NeuronResetMaterialRequest right = context.CreateRequest();

        // When: Their complete request identities are compared.
        bool equal = left == right;

        // Then: Equality and hashing agree across the independent captures.
        Assert.True(equal);
        Assert.True(left.Equals(right));
        Assert.False(left != right);
        Assert.Equal(left.GetHashCode(), right.GetHashCode());
    }

    /// <summary>Verifies ordered selection values participate in request identity.</summary>
    [Fact]
    public void ShouldCompareUnequalWhenSelectionSequenceDiffers()
    {
        // Given: Two requests whose only difference is the selected unit.
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialRequest left = context.CreateRequest();
        NeuronResetMaterialRequest right = context.CreateRequest(selections: [context.SelectionAt(0, 2)]);

        // When: Their complete request identities are compared.
        bool unequal = left != right;

        // Then: The different ordered selection remains distinct.
        Assert.True(unequal);
        Assert.False(left.Equals(right));
        Assert.False(left == right);
    }
}
