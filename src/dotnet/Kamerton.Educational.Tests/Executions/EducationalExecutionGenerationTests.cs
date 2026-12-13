using System;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Native transaction freshness is independent of parameter bits and survives authenticated restart.</summary>
public sealed class EducationalExecutionGenerationTests
{
    /// <summary>
    /// Repeated all-frozen updates keep exact values while preserving distinct, restartable transaction generations.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "q8")]
    public void ShouldRetainDistinctGenerationsAndContinuationWhenFrozenStateIsReloaded(bool hybrid)
    {
        // Given: One initialized lineage and an explicit complete freeze mask.
        EducationalExecution native = Training(hybrid: hybrid);
        string[] frozen = Frozen(native.ModelConfiguration);
        string originalFingerprint = Fingerprint(native);
        string previousGeneration = native.Snapshot.ParameterGenerationId.Value;
        for (ulong update = 1; update <= 3; update++)
        {
            // When: A frozen step and its authenticated checkpoint restart precede the same next continuation.
            _ = native.TrainStep(Workload(), Input(), Target(false), "arbitrary-native-cache-label", frozen);
            using EducationalExecutionCheckpoint checkpoint = native.DumpState();
            EducationalExecution restored = EducationalExecutionPublicConsumer.Resume(
                checkpoint,
                native.ModelConfiguration,
                EducationalExecutionTestContext.Optimizer(hybrid),
                false
            );

            // Then: Freshness advances without any parameter-bit change and exact generation/descriptor bytes survive
            // restart.
            Assert.NotEqual(previousGeneration, native.Snapshot.ParameterGenerationId.Value);
            Assert.NotEqual(originalFingerprint, native.Snapshot.ParameterGenerationId.Value);
            Assert.Equal(originalFingerprint, Fingerprint(native));
            Assert.Equal(native.Snapshot.ParameterGenerationId, restored.Snapshot.ParameterGenerationId);
            Assert.Equal(update, restored.Snapshot.UpdateCount);
            using EducationalExecutionCheckpoint roundTrip = restored.DumpState();
            Assert.Equal(checkpoint.CompositeSha256, roundTrip.CompositeSha256);
            EducationalExecutionStepResult expected = native.TrainStep(
                Workload(),
                Input(),
                Target(false),
                "next",
                frozen
            );
            EducationalExecutionStepResult actual = restored.TrainStep(
                Workload(),
                Input(),
                Target(false),
                "different-label",
                frozen
            );
            Assert.Equal(expected.Snapshot.ParameterGenerationId, actual.Snapshot.ParameterGenerationId);
            _ = native.LoadState(checkpoint);
            previousGeneration = native.Snapshot.ParameterGenerationId.Value;
        }
    }

    /// <summary>
    /// Different original bytes that round to identical BF16 graph values remain distinct transaction authority.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "original-input")]
    [InlineData(true, Label = "original-target")]
    public void ShouldDistinguishOriginalPhaseSourcesWhenTheirStoredValuesAndGradientsAgree(bool changeTarget)
    {
        // Given: BF16 executions whose changed original source differs below the same BF16 rounding midpoint.
        EducationalExecution left = Training(bfloat16: true);
        EducationalExecution right = Training(bfloat16: true);
        TensorView inputLeft = Values([0.25F, -0.5F], 1, 2);
        TensorView inputRight = changeTarget ? inputLeft : Values([0.2501F, -0.5F], 1, 2);
        TensorView targetLeft = Values([0.5F, -0.25F], 1, 2);
        TensorView targetRight = changeTarget ? Values([0.5001F, -0.25F], 1, 2) : targetLeft;
        EducationalExecutionBackwardResult first = Backward(left, inputLeft, targetLeft);
        EducationalExecutionBackwardResult second = Backward(right, inputRight, targetRight);
        foreach (string name in first.Gradients.Keys)
        {
            TensorBitAssertions.Equal(first.Gradients[name], second.Gradients[name]);
        }

        // When: Identical complete gradients are applied with all cohorts frozen.
        _ = left.ApplyOptimizer(first, Frozen(left.ModelConfiguration));
        _ = right.ApplyOptimizer(second, Frozen(right.ModelConfiguration));

        // Then: Original source content, not rounded values or arbitrary batch labels, distinguishes freshness.
        Assert.Equal(Fingerprint(left), Fingerprint(right));
        Assert.NotEqual(left.Snapshot.ParameterGenerationId, right.Snapshot.ParameterGenerationId);
    }

    /// <summary>Train's step-prefix spelling cannot change the logical phase transaction.</summary>
    [Fact]
    public void ShouldPreserveGenerationWhenOnlyTransportRoleNamesDiffer()
    {
        // Given: Equal native backward gradients and phase sources, with one projected as train's first step.
        EducationalExecution left = Training();
        EducationalExecution right = Training();
        EducationalExecutionBackwardResult first = Backward(left, Input(), Target(false));
        EducationalExecutionBackwardResult second = Backward(right, Input(), Target(false));
        OptimizerPhaseIdentity ordinary = first.PhaseIdentity!;
        OptimizerPhaseIdentity train = new(
            ordinary.ConfigurationSha256,
            Rename(ordinary.Input, "step_00000000_input"),
            Rename(ordinary.Target, "step_00000000_target")
        );

        // When: The trusted imported-gradient entry consumes the corresponding actual phase identities.
        _ = left.ApplyOptimizerGradients(first.GradientRegistry, phase: ordinary);
        _ = right.ApplyOptimizerGradients(second.GradientRegistry, phase: train);

        // Then: The logical phase projection is identical without changing report-facing source names.
        Assert.Equal(left.Snapshot.ParameterGenerationId, right.Snapshot.ParameterGenerationId);
        Assert.Equal("step_00000000_input", train.Input.GetProperty("name").GetString());
    }

    /// <summary>
    /// Reset freshness uses the exact specified omitted-key event projection, without a digest cycle.
    /// </summary>
    [Fact]
    public void ShouldDeriveResetGenerationWhenTheCompleteEventOmitsItsPostGenerationKey()
    {
        // Given: Equal source lineages and reset coordinates, differing only in authenticated action identity.
        EducationalExecution left = Training();
        EducationalExecution right = Training();
        _ = left.ResetNeurons([new NeuronCoordinate(0, 0)], new string('a', 64));
        _ = right.ResetNeurons([new NeuronCoordinate(0, 0)], new string('b', 64));

        // When: Independently project the actual produced event without the post-generation member.
        using EducationalExecutionCheckpoint checkpoint = left.DumpState();
        JsonObject projection = JsonNode.Parse(checkpoint.LastResetEventPayload)!.AsObject();
        Assert.True(projection.Remove("post_parameter_generation_id"));
        byte[] canonical = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(projection));
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData("kamerton.dotnet_educational.reset-generation/v1\0"u8);
        hash.AppendData(canonical);

        // Then: Exact event-domain generation agrees; equal material bytes with different action authority do not share
        // freshness.
        Assert.Equal(Convert.ToHexStringLower(hash.GetHashAndReset()), left.Snapshot.ParameterGenerationId.Value);
        Assert.Equal(Fingerprint(left), Fingerprint(right));
        Assert.NotEqual(left.Snapshot.ParameterGenerationId, right.Snapshot.ParameterGenerationId);
    }

    private static EducationalExecutionBackwardResult Backward(
        EducationalExecution owner,
        TensorView input,
        TensorView target
    )
    {
        return owner.Backward(
            Workload(),
            owner.Forward(Workload(), input, "native", target, retainActivationCache: true),
            target,
            "native"
        );
    }

    /// <summary>
    /// The admitted phase owns JSON content independently of the producer decoder's disposable document.
    /// </summary>
    [Fact]
    public void ShouldRetainOriginalPhaseContentsWhenTheSourceDocumentIsDisposed()
    {
        // Given: Actual native input/target identities and an explicit canonical empty-freeze authority.
        EducationalExecution owner = Training();
        OptimizerPhaseIdentity original = Backward(owner, Input(), Target(false)).PhaseIdentity!;
        byte[] freezeBytes = "{\"frozen_cohort_ordinals\":[]}"u8.ToArray();
        JsonElement freeze = GraphSnapshotBinding.ContentIdentity(
            new ArtifactReference(
                "freeze_selection",
                ProtocolConstants.ContractId,
                "application/json",
                "fixture",
                freezeBytes.Length.ToString(CultureInfo.InvariantCulture),
                Convert.ToHexStringLower(SHA256.HashData(freezeBytes))
            )
        );
        OptimizerPhaseIdentity retained;

        // When: Capture from one decoder document, then close that document before any consumer reads the phase.
        using (
            JsonDocument source = JsonDocument.Parse(
                JsonSerializer.SerializeToUtf8Bytes(
                    new
                    {
                        input = original.Input,
                        target = original.Target,
                        freeze,
                    }
                )
            )
        )
        {
            retained = new(
                original.ConfigurationSha256,
                source.RootElement.GetProperty("input"),
                source.RootElement.GetProperty("target"),
                source.RootElement.GetProperty("freeze")
            );
        }

        // Then: All three owned identities retain their original exact JSON projection.
        Assert.Equal(original.Input.GetRawText(), retained.Input.GetRawText());
        Assert.Equal(original.Target.GetRawText(), retained.Target.GetRawText());
        Assert.Equal(freeze.GetRawText(), retained.FreezeSelection!.Value.GetRawText());
    }

    /// <summary>
    /// The graph-backed imported entry never silently becomes optimizer-only when its phase is missing.
    /// </summary>
    [Fact]
    public void ShouldPreserveStateAndLiveCacheWhenImportedGradientsLackTheirPhase()
    {
        // Given: Current native gradients and a newer live cache on the same unchanged owner.
        EducationalExecution owner = Training();
        EducationalExecutionBackwardResult gradients = Backward(owner, Input(), Target(false));
        EducationalExecutionForwardResult live = owner.Forward(
            Workload(),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );
        using EducationalExecutionCheckpoint before = owner.DumpState();

        // When: The graph-backed imported route receives no original phase authority.
        Assert.Throws<ArgumentNullException>(() => owner.ApplyOptimizerGradients(gradients.GradientRegistry, null!));

        // Then: Complete state is unchanged and the pre-existing cache still admits its one backward.
        using EducationalExecutionCheckpoint after = owner.DumpState();
        Assert.Equal(before.CompositeSha256, after.CompositeSha256);
        _ = owner.Backward(Workload(), live, Target(false), "retained");
    }

    private static string[] Frozen(ModelConfiguration model)
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(model));
        return
        [
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ];
    }

    private static string Fingerprint(EducationalExecution owner)
    {
        return SnapshotParameterIdentity.Create(owner.ModelConfiguration, owner.Snapshot.Parameters).FingerprintSha256;
    }

    private static JsonElement Rename(JsonElement identity, string name)
    {
        JsonObject copy = JsonNode.Parse(identity.GetRawText())!.AsObject();
        copy["name"] = name;
        return JsonSerializer.SerializeToElement(copy);
    }
}
