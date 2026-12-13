using System;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Tests.Graph;
using Xunit;

namespace Kamerton.Educational.Tests.Parameter.Registry;

/// <summary>Verifies private complete next-generation parameter construction.</summary>
public sealed class ParameterRegistryUpdateTests
{
    private const string ExpectedUpdatedFingerprint =
        "6bd387cc1bd0dd95832838cf7ac2e23f032226e3b4126c4d1d3802cbf971c61b";

    /// <summary>Verifies sequential chunk writes publish one owned fingerprinted generation.</summary>
    [Fact]
    public void ShouldPublishOwnedNextGenerationWhenEveryValueIsWrittenSequentially()
    {
        // Given: A current registry, private update transaction, and complete next values
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        float[] currentFirst = ParameterRegistryTestData.Values(current, "input_projection.weight");
        float[][] nextValues = ParameterRegistryUpdateTestData.NextValues(current);
        float[] expectedNextFirst = (float[])nextValues[0].Clone();
        ParameterRegistryUpdate update = ParameterRegistryUpdate.Begin(current);

        // When: Every tensor is written in bounded sequential chunks and completed
        ParameterRegistryUpdateTestData.WriteAll(update, nextValues, current.Count);
        ParameterRegistry next = update.Complete();
        foreach (float[] source in nextValues)
        {
            Array.Fill(source, 999.0F);
        }

        // Then: The next registry owns exact values and identity while current remains unchanged
        Assert.Equal(ExpectedUpdatedFingerprint, next.Fingerprint.Value);
        Assert.NotEqual(next.Fingerprint, next.ParameterGenerationId);
        Assert.Equal(expectedNextFirst, ParameterRegistryTestData.Values(next, "input_projection.weight"));
        Assert.Equal(currentFirst, ParameterRegistryTestData.Values(current, "input_projection.weight"));
        Assert.NotEqual(current.ParameterGenerationId, next.ParameterGenerationId);
        Assert.NotEqual(current[0].Tensor.StorageIdentity, next[0].Tensor.StorageIdentity);
        Assert.Equal(current.ParameterGenerationId, update.SourceParameterGenerationId);
    }

    /// <summary>Verifies a duplicate, gap, invalid range, or nonfinite write refuses atomically.</summary>
    /// <param name="mutation">The single write mutation.</param>
    [Theory]
    [InlineData("empty-block", Label = "empty-block")]
    [InlineData("out-of-order-index", Label = "out-of-order-parameter-index")]
    [InlineData("duplicate-offset", Label = "duplicate-already-written-offset")]
    [InlineData("gap-offset", Label = "gap-between-blocks")]
    [InlineData("crosses-tensor-end", Label = "block-crosses-tensor-end")]
    [InlineData("not-a-number", Label = "parameter-not-a-number")]
    [InlineData("positive-infinity", Label = "parameter-positive-infinity")]
    [InlineData("negative-infinity", Label = "parameter-negative-infinity")]
    [InlineData("late-nonfinite", Label = "nonfinite-value-in-final-parameter")]
    public void ShouldRejectWriteWhenParameterBlockIsInvalid(string mutation)
    {
        // Given: A current registry and one precisely mutated update request
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        float[] original = ParameterRegistryTestData.Values(current, "input_projection.weight");
        ParameterRegistryUpdate update = ParameterRegistryUpdate.Begin(current);

        // When: The invalid block is submitted to the private update
        ParameterRegistryException error = Assert.Throws<ParameterRegistryException>(() =>
            ApplyInvalidWrite(update, current, mutation)
        );

        // Then: No next registry completes and the current generation is unchanged
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
        Assert.Throws<ParameterRegistryException>(() => update.Complete());
        Assert.Equal(original, ParameterRegistryTestData.Values(current, "input_projection.weight"));
    }

    /// <summary>Verifies completion requires every planned value with no implicit fill.</summary>
    /// <param name="writeExtent">The incomplete prefix to write.</param>
    [Theory]
    [InlineData("none", Label = "no-values-written")]
    [InlineData("partial-first", Label = "partial-first-parameter")]
    [InlineData("missing-final", Label = "complete-prefix-missing-final-parameter")]
    public void ShouldRejectCompleteWhenParameterWritesAreIncomplete(string writeExtent)
    {
        // Given: A parameter update with only the selected incomplete prefix written
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        float[][] values = ParameterRegistryUpdateTestData.NextValues(current);
        ParameterRegistryUpdate update = ParameterRegistryUpdate.Begin(current);
        WriteIncompletePrefix(update, values, current.Count, writeExtent);

        // When: Completion is requested before the full plan is present
        ParameterRegistryException error = Assert.Throws<ParameterRegistryException>(() => update.Complete());

        // Then: The incomplete next generation remains unpublished
        Assert.Contains("every planned value", error.Message, StringComparison.Ordinal);
        Assert.Equal(ParameterRegistryTestData.ExpectedFingerprint, current.ParameterGenerationId.Value);
    }

    /// <summary>Verifies a completed transaction cannot accept writes or complete twice.</summary>
    [Fact]
    public void ShouldRejectReuseWhenParameterUpdateHasCompleted()
    {
        // Given: A transaction that has published its complete next generation
        ParameterRegistry current = GradientRegistryTestData.CreateParameterRegistry();
        float[][] values = ParameterRegistryUpdateTestData.NextValues(current);
        ParameterRegistryUpdate update = ParameterRegistryUpdate.Begin(current);
        ParameterRegistryUpdateTestData.WriteAll(update, values, current.Count);
        _ = update.Complete();

        // When: A second write and a second completion are attempted
        ParameterRegistryException writeError = Assert.Throws<ParameterRegistryException>(() =>
            update.WriteParameterBlock(0, 0, [1.0F])
        );
        ParameterRegistryException completionError = Assert.Throws<ParameterRegistryException>(() => update.Complete());

        // Then: Both after-completion operations refuse the sealed transaction
        Assert.Contains("already complete", writeError.Message, StringComparison.Ordinal);
        Assert.Contains("already complete", completionError.Message, StringComparison.Ordinal);
    }

    private static void ApplyInvalidWrite(ParameterRegistryUpdate update, ParameterRegistry current, string mutation)
    {
        switch (mutation)
        {
            case "empty-block":
                update.WriteParameterBlock(0, 0, []);
                break;
            case "out-of-order-index":
                update.WriteParameterBlock(1, 0, [1.0F]);
                break;
            case "duplicate-offset":
                update.WriteParameterBlock(0, 0, [10.5F, 11.5F]);
                update.WriteParameterBlock(0, 0, [12.5F]);
                break;
            case "gap-offset":
                update.WriteParameterBlock(0, 0, [10.5F, 11.5F]);
                update.WriteParameterBlock(0, 3, [13.5F]);
                break;
            case "crosses-tensor-end":
                update.WriteParameterBlock(0, 0, [1.0F, 2.0F, 3.0F, 4.0F, 5.0F]);
                break;
            case "not-a-number":
                update.WriteParameterBlock(0, 0, [float.NaN]);
                break;
            case "positive-infinity":
                update.WriteParameterBlock(0, 0, [float.PositiveInfinity]);
                break;
            case "negative-infinity":
                update.WriteParameterBlock(0, 0, [float.NegativeInfinity]);
                break;
            case "late-nonfinite":
                float[][] values = ParameterRegistryUpdateTestData.NextValues(current);
                ParameterRegistryUpdateTestData.WritePrefix(update, values, current.Count - 1);
                update.WriteParameterBlock(current.Count - 1, 0, [float.NaN]);
                break;
            default:
                throw new InvalidOperationException("Unknown test mutation.");
        }
    }

    private static void WriteIncompletePrefix(
        ParameterRegistryUpdate update,
        float[][] values,
        int parameterCount,
        string writeExtent
    )
    {
        if (writeExtent == "partial-first")
        {
            update.WriteParameterBlock(0, 0, values[0].AsSpan(0, 1));
        }
        else if (writeExtent == "missing-final")
        {
            ParameterRegistryUpdateTestData.WritePrefix(update, values, parameterCount - 1);
        }
    }
}

internal static class ParameterRegistryUpdateTestData
{
    internal static float[][] NextValues(ParameterRegistry registry)
    {
        float[][] values = new float[registry.Count][];
        for (int parameterIndex = 0; parameterIndex < values.Length; parameterIndex++)
        {
            int elementCount = checked((int)registry[parameterIndex].Tensor.Shape.ElementCount);
            values[parameterIndex] = new float[elementCount];
            for (int elementIndex = 0; elementIndex < elementCount; elementIndex++)
            {
                values[parameterIndex][elementIndex] = ((parameterIndex + 1) * 10.0F) + elementIndex + 0.5F;
            }
        }

        return values;
    }

    internal static void WriteAll(ParameterRegistryUpdate update, float[][] values, int parameterCount)
    {
        WritePrefix(update, values, parameterCount);
    }

    internal static void WritePrefix(ParameterRegistryUpdate update, float[][] values, int parameterCount)
    {
        for (int parameterIndex = 0; parameterIndex < parameterCount; parameterIndex++)
        {
            float[] parameterValues = values[parameterIndex];
            int firstCount = Math.Min(2, parameterValues.Length);
            update.WriteParameterBlock(parameterIndex, 0, parameterValues.AsSpan(0, firstCount));
            if (firstCount < parameterValues.Length)
            {
                update.WriteParameterBlock(
                    parameterIndex,
                    checked((ulong)firstCount),
                    parameterValues.AsSpan(firstCount)
                );
            }
        }
    }
}
