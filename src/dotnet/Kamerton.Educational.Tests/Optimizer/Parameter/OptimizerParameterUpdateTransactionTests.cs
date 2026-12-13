using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Graph;
using Kamerton.Educational.Tests.Parameter.Registry;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Parameter;

/// <summary>Verifies runner composition of the consumer-owned parameter update port.</summary>
public sealed class OptimizerParameterUpdateTransactionTests
{
    /// <summary>Verifies completion returns an authenticated source over one engine candidate.</summary>
    [Fact]
    public void ShouldReturnAuthenticatedSourceWhenAdapterCompletesEveryParameter()
    {
        // Given: A current engine registry and its runner-owned optimizer transaction adapter
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        float[][] values = ParameterRegistryUpdateTestData.NextValues(current);
        OptimizerParameterUpdateTransactionAdapter adapter = new(current);
        IOptimizerParameterUpdateTransaction transaction = adapter;
        ParameterShapePlan plan = ParameterShapePlan.Create(ParameterRegistryTestData.Configuration(outputBias: true));

        // When: Optimizer-facing writes complete and return a read-only next source
        OptimizerParameterUpdateTransactionTestData.WriteAll(transaction, values, current.Count);
        IOptimizerParameterSource nextSource = transaction.Complete();
        OptimizerParameterSourceAdapter nextAdapter = Assert.IsType<OptimizerParameterSourceAdapter>(nextSource);
        ParameterRegistry nextRegistry = nextAdapter.Registry;
        OptimizerParameterInventory inventory = OptimizerParameterInventory.Authenticate(plan, nextSource);
        float[] copied = new float[2];
        inventory.CopyParameterBlock(0, 1, copied);

        // Then: Only the returned source carries the complete engine candidate and generation
        Assert.Equal([11.5F, 12.5F], copied);
        Assert.Equal(nextRegistry.ParameterGenerationId.Value, inventory.GenerationId.Value);
        Assert.Equal(current.ParameterGenerationId.Value, transaction.SourceParameterGenerationId.Value);
        Assert.NotEqual(current.ParameterGenerationId, nextRegistry.ParameterGenerationId);
        Assert.Equal(ParameterRegistryTestData.ExpectedFingerprint, current.ParameterGenerationId.Value);
    }

    /// <summary>Verifies an incomplete transaction returns no parameter-source candidate.</summary>
    [Fact]
    public void ShouldExposeNoRegistryWhenAdapterHasNotCompleted()
    {
        // Given: A newly composed update adapter with no parameter writes
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        OptimizerParameterUpdateTransactionAdapter adapter = new(current);
        IOptimizerParameterUpdateTransaction transaction = adapter;

        // When: Completion is attempted while the private candidate remains incomplete
        OptimizerException completionError = Assert.Throws<OptimizerException>(() => transaction.Complete());

        // Then: The engine refusal is translated and the source registry remains unchanged
        Assert.IsType<ParameterRegistryException>(completionError.InnerException);
        Assert.Equal(ParameterRegistryTestData.ExpectedFingerprint, current.ParameterGenerationId.Value);
    }

    /// <summary>Verifies invalid writes remain optimizer errors at the consumer-owned seam.</summary>
    /// <param name="mutation">The invalid optimizer-facing write.</param>
    [Theory]
    [InlineData("out-of-order", Label = "out-of-order-parameter-index")]
    [InlineData("gap", Label = "gap-after-valid-prefix")]
    [InlineData("nonfinite", Label = "nonfinite-parameter-value")]
    public void ShouldTranslateRefusalWhenOptimizerWriteIsInvalid(string mutation)
    {
        // Given: A runner adapter and one invalid optimizer-owned write request
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        OptimizerParameterUpdateTransactionAdapter adapter = new(current);
        IOptimizerParameterUpdateTransaction transaction = adapter;

        // When: The invalid write reaches the engine-owned private buffer
        OptimizerException error = Assert.Throws<OptimizerException>(() => ApplyInvalidWrite(transaction, mutation));

        // Then: The optimizer sees a typed refusal and the source registry remains unchanged
        Assert.IsType<ParameterRegistryException>(error.InnerException);
        Assert.Equal(ParameterRegistryTestData.ExpectedFingerprint, current.ParameterGenerationId.Value);
    }

    private static void ApplyInvalidWrite(IOptimizerParameterUpdateTransaction transaction, string mutation)
    {
        switch (mutation)
        {
            case "out-of-order":
                transaction.WriteParameterBlock(1, 0, [1.0F]);
                break;
            case "gap":
                transaction.WriteParameterBlock(0, 0, [10.5F]);
                transaction.WriteParameterBlock(0, 2, [12.5F]);
                break;
            case "nonfinite":
                transaction.WriteParameterBlock(0, 0, [float.NaN]);
                break;
            default:
                throw new InvalidOperationException("Unknown test mutation.");
        }
    }
}

internal static class OptimizerParameterUpdateTransactionTestData
{
    internal static void WriteAll(
        IOptimizerParameterUpdateTransaction transaction,
        float[][] values,
        int parameterCount
    )
    {
        for (int parameterIndex = 0; parameterIndex < parameterCount; parameterIndex++)
        {
            float[] parameterValues = values[parameterIndex];
            int firstCount = Math.Min(2, parameterValues.Length);
            transaction.WriteParameterBlock(parameterIndex, 0, parameterValues.AsSpan(0, firstCount));
            if (firstCount < parameterValues.Length)
            {
                transaction.WriteParameterBlock(
                    parameterIndex,
                    checked((ulong)firstCount),
                    parameterValues.AsSpan(firstCount)
                );
            }
        }
    }
}
