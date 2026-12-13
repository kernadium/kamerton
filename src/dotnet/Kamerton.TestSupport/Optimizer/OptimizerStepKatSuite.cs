using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>
/// Complete AdamW and hybrid-q8 optimizer steps: three steps on one small model, with the stored SHA-256 of every
/// updated parameter and of every optimizer-state record after each step. The stored values come from the canonical
/// reference's own transaction; each engine applies the same inputs through its own optimizer and reports the digests
/// of its own parameters and state records.
/// </summary>
public abstract class OptimizerStepKatSuite
{
    private const string FixtureName = "adamw-step-kat.json";

    /// <summary>Applies the three steps of one case with the engine's optimizer and digests every result.</summary>
    /// <param name="model">The model the parameters belong to.</param>
    /// <param name="optimizer">The optimizer configuration.</param>
    /// <param name="frozenCohorts">The frozen update cohort ordinals of each step.</param>
    /// <returns>One digest set per step, in step order.</returns>
    internal abstract StepDigests[] ApplySteps(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        string[][] frozenCohorts
    );

    /// <summary>Verifies every parameter and state record after each step against the canonical digests.</summary>
    /// <param name="caseIndex">The case of the stored file.</param>
    [Theory]
    [InlineData(0, Label = "adamw32-small-input")]
    [InlineData(1, Label = "adamw32-wide-input")]
    [InlineData(2, Label = "hybrid-q8-small-input")]
    [InlineData(3, Label = "hybrid-q8-wide-input")]
    public void ShouldMatchEveryStoredDigestWhenThreeStepsAreApplied(int caseIndex)
    {
        // Given: One stored case: its model, optimizer, deterministic inputs and the canonical digests per step.
        using JsonDocument document = JsonDocument.Parse(
            File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", FixtureName))
        );
        JsonElement storedCase = document.RootElement.GetProperty("cases")[caseIndex];
        OptimizerVariant variant = storedCase.GetProperty("variant").GetString() switch
        {
            "adamw32" => OptimizerVariant.AdamW32,
            "hybrid_blockwise_adamw8bit" => OptimizerVariant.HybridBlockwiseAdamW8Bit,
            _ => throw new InvalidOperationException("Unexpected optimizer variant."),
        };
        ModelConfiguration model = new(
            inputWidth: storedCase.GetProperty("input_width").GetInt32(),
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
        OptimizerConfiguration optimizer = new(
            variant,
            learningRate: 0.03125,
            betaOne: 0.5,
            betaTwo: 0.25,
            optimizerEpsilon: 0.0009765625,
            weightDecay: 0.125,
            new OptimizerVariantPayload()
        );
        JsonElement[] storedSteps = [.. storedCase.GetProperty("steps").EnumerateArray()];
        string[][] frozen =
        [
            .. storedSteps.Select(step =>
                step.GetProperty("frozen_cohorts").EnumerateArray().Select(ordinal => ordinal.GetString()!).ToArray()
            ),
        ];

        // When: The engine applies the three steps to the shared inputs.
        StepDigests[] actual = ApplySteps(model, optimizer, frozen);

        // Then: No parameter and no state record differs from the canonical digest after any step.
        Assert.Equal(storedSteps.Length, actual.Length);
        List<string> mismatches = [];
        for (int step = 0; step < storedSteps.Length; step++)
        {
            mismatches.AddRange(
                Differences(step, "parameter", storedSteps[step].GetProperty("parameters"), actual[step].Parameters)
            );
            mismatches.AddRange(
                Differences(
                    step,
                    "state record",
                    storedSteps[step].GetProperty("state_records"),
                    actual[step].StateRecords
                )
            );
        }

        Assert.Empty(mismatches);
    }

    /// <summary>Hex SHA-256 of bytes, the digest the stored file uses.</summary>
    /// <param name="bytes">The little-endian parameter bytes or the state record payload.</param>
    /// <returns>The lowercase hexadecimal digest.</returns>
    internal static string Digest(ReadOnlySpan<byte> bytes)
    {
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    private static List<string> Differences(
        int step,
        string kind,
        JsonElement stored,
        IReadOnlyDictionary<string, string> actual
    )
    {
        List<string> differences = [];
        foreach (JsonProperty entry in stored.EnumerateObject())
        {
            if (!actual.TryGetValue(entry.Name, out string? digest) || digest != entry.Value.GetString())
            {
                differences.Add($"step {step} {kind} {entry.Name}");
            }
        }

        differences.AddRange(
            actual
                .Keys.Where(name => !stored.TryGetProperty(name, out _))
                .Select(name => $"step {step} extra {kind} {name}")
        );
        return differences;
    }

    /// <summary>The deterministic inputs of the stored cases: small-integer patterns over powers of two.</summary>
    internal static class StepInputs
    {
        /// <summary>The initial values of one parameter, in its row-major order.</summary>
        /// <param name="elementCount">The number of elements of the parameter.</param>
        /// <returns>The values.</returns>
        internal static float[] Initial(ulong elementCount)
        {
            return Pattern(elementCount, period: 7, denominator: 16, shift: 0);
        }

        /// <summary>The gradient values of one parameter at one step, in its row-major order.</summary>
        /// <param name="elementCount">The number of elements of the parameter.</param>
        /// <param name="step">The step ordinal, from zero.</param>
        /// <returns>The values.</returns>
        internal static float[] Gradient(ulong elementCount, int step)
        {
            return Pattern(elementCount, period: 5, denominator: 32, shift: step);
        }

        private static float[] Pattern(ulong elementCount, int period, int denominator, int shift)
        {
            float[] values = new float[checked((int)elementCount)];
            for (int index = 0; index < values.Length; index++)
            {
                values[index] = (((index + shift) % period) - (period / 2)) / (float)denominator;
            }

            return values;
        }
    }

    /// <summary>The digests of the parameters and of the state records after one step.</summary>
    /// <param name="Parameters">The digest of each parameter by canonical name.</param>
    /// <param name="StateRecords">The digest of each state record payload by record name.</param>
    internal sealed record StepDigests(
        IReadOnlyDictionary<string, string> Parameters,
        IReadOnlyDictionary<string, string> StateRecords
    );
}
