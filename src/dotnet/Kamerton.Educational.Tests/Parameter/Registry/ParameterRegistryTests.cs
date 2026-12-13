using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Xunit;
using static Kamerton.Educational.Tests.Parameter.Registry.ParameterRegistryTestData;

namespace Kamerton.Educational.Tests.Parameter.Registry;

/// <summary>Verifies complete, atomic, engine-owned GRAPH-001 parameter admission.</summary>
public sealed class ParameterRegistryTests
{
    /// <summary>Verifies exact constants, order, ownership, and Python-compatible identity.</summary>
    [Fact]
    public void ShouldPublishCompleteOwnedRegistryWhenAllMatrixCandidatesAreCanonical()
    {
        // Given: a complete canonical matrix candidate set for a biased configuration.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);

        // When: the initial parameter registry is created.
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, fixture.Candidates);

        // Then: the registry publishes complete ordered owned values and the pinned identity.
        Assert.Equal(8, registry.Count);
        Assert.Equal(ExpectedFingerprint, registry.ParameterGenerationId.Value);
        Assert.Equal(
            [
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
                "output_projection.bias",
            ],
            Names(registry)
        );
        Assert.Equal([1F, 1F], Values(registry, "blocks.00000000.normalization_scale"));
        Assert.Equal([1F, 1F], Values(registry, "final_normalization.normalization_scale"));
        float[] bias = Values(registry, "output_projection.bias");
        Assert.Equal([0F, 0F], bias);
        Assert.All(bias, value => Assert.Equal(0, BitConverter.SingleToInt32Bits(value)));
        AssertOwnedAndDistinct(registry, fixture);
    }

    /// <summary>Verifies the conditional bias is absent while all other constants remain complete.</summary>
    [Fact]
    public void ShouldOmitBiasWhenConfigurationDisablesOutputBias()
    {
        // Given: a complete candidate set for a configuration with output bias disabled.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: false);
        CandidateFixture fixture = Candidates(configuration);

        // When: the initial parameter registry is created.
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, fixture.Candidates);

        // Then: only the conditional bias is omitted from the complete registry.
        Assert.Equal(7, registry.Count);
        Assert.DoesNotContain("output_projection.bias", Names(registry));
        Assert.Equal([1F, 1F], Values(registry, "final_normalization.normalization_scale"));
    }
}

/// <summary>Verifies malformed matrix candidates refuse complete registry publication.</summary>
public sealed class ParameterRegistryAdmissionTests
{
    /// <summary>Verifies count authentication refuses a missing random matrix.</summary>
    [Fact]
    public void ShouldRejectCandidateSetWhenMatrixIsMissing()
    {
        // Given: a canonical candidate set with its final matrix removed.
        CandidateFixture fixture = Candidates(ParameterRegistryTestData.Configuration(outputBias: true));
        fixture.Candidates.RemoveAt(fixture.Candidates.Count - 1);

        // When: registry creation validates the incomplete candidate count.
        void Act()
        {
            ParameterRegistry.CreateInitial(
                ParameterRegistryTestData.Configuration(outputBias: true),
                fixture.Candidates
            );
        }

        // Then: publication is rejected for the missing matrix.
        Assert.Throws<ParameterRegistryException>(Act);
    }

    /// <summary>Verifies count authentication refuses an extra random matrix.</summary>
    [Fact]
    public void ShouldRejectCandidateSetWhenMatrixIsExtra()
    {
        // Given: a canonical candidate set with one duplicate matrix appended.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        fixture.Candidates.Add(fixture.Candidates[^1]);

        // When: registry creation validates the excessive candidate count.
        void Act()
        {
            ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        }

        // Then: publication is rejected for the extra matrix.
        Assert.Throws<ParameterRegistryException>(Act);
    }

    /// <summary>Verifies canonical order is authenticated even for equal-shaped matrices.</summary>
    [Fact]
    public void ShouldRejectCandidateSetWhenMatricesAreReordered()
    {
        // Given: a complete candidate set with two equal-shaped matrices reordered.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        (fixture.Candidates[1], fixture.Candidates[2]) = (fixture.Candidates[2], fixture.Candidates[1]);

        // When: registry creation authenticates canonical candidate order.
        void Act()
        {
            ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        }

        // Then: publication is rejected for the reordered matrices.
        Assert.Throws<ParameterRegistryException>(Act);
    }

    /// <summary>Verifies each candidate name is authenticated against its plan position.</summary>
    [Fact]
    public void ShouldRejectCandidateSetWhenNameDoesNotMatchPlan()
    {
        // Given: a candidate whose name differs from its canonical plan position.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        fixture.Candidates[0] = new InitialMatrixCandidate(
            new ParameterName("output_projection.weight"),
            fixture.Candidates[0].Tensor
        );

        // When: registry creation authenticates candidate names against the plan.
        void Act()
        {
            ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        }

        // Then: publication is rejected for the mismatched name.
        Assert.Throws<ParameterRegistryException>(Act);
    }

    /// <summary>Verifies logical shape is authenticated independently of element count.</summary>
    [Fact]
    public void ShouldRejectCandidateSetWhenShapeDoesNotMatchPlan()
    {
        // Given: a candidate with the right element count but a noncanonical logical shape.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        TensorView wrongShape = TensorView.AdmitContiguous(
            [1F, 2F, 3F, 4F],
            new TensorShape([1, 4]),
            ElementDType.Binary32
        );
        fixture.Candidates[0] = new InitialMatrixCandidate(fixture.Candidates[0].Name, wrongShape);

        // When: registry creation authenticates candidate shapes against the plan.
        void Act()
        {
            ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        }

        // Then: publication is rejected for the mismatched shape.
        Assert.Throws<ParameterRegistryException>(Act);
    }

    /// <summary>Verifies only exact fp32 matrix storage enters the master registry.</summary>
    [Fact]
    public void ShouldRejectCandidateSetWhenDTypeIsNotBinary32()
    {
        // Given: a candidate stored as bfloat16 instead of master binary32.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        BFloat16 one = BitConverter.UInt16BitsToBFloat16(0x3F80);
        TensorView wrongDtype = TensorView.AdmitContiguous(
            [one, one, one, one],
            new TensorShape([2, 2]),
            ElementDType.BFloat16
        );
        fixture.Candidates[0] = new InitialMatrixCandidate(fixture.Candidates[0].Name, wrongDtype);

        // When: registry creation authenticates the candidate storage dtype.
        void Act()
        {
            ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        }

        // Then: publication is rejected for the non-binary32 matrix.
        Assert.Throws<ParameterRegistryException>(Act);
    }

    /// <summary>Verifies all nonfinite matrix values refuse the whole candidate.</summary>
    /// <param name="nonfinite">The nonfinite fp32 value to inject.</param>
    [Theory]
    [InlineData(float.NaN, Label = "nan")]
    [InlineData(float.PositiveInfinity, Label = "positive-infinity")]
    [InlineData(float.NegativeInfinity, Label = "negative-infinity")]
    public void ShouldRejectCandidateSetWhenMatrixContainsNonfiniteValue(float nonfinite)
    {
        // Given: a complete candidate set containing one injected nonfinite value.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        fixture.Storage[^1][^1] = nonfinite;

        // When: registry creation validates all matrix values.
        void Act()
        {
            ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        }

        // Then: publication is rejected without mutating the source value.
        Assert.Throws<ParameterRegistryException>(Act);
        Assert.Equal(nonfinite, fixture.Storage[^1][^1]);
    }

    /// <summary>Verifies source mutation cannot alter owned bytes or generation identity.</summary>
    [Fact]
    public void ShouldRemainStableWhenSourceStorageMutatesAfterCreation()
    {
        // Given: an owned registry and its captured values and generation identity.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
        float[] captured = Values(registry, "input_projection.weight");
        string generation = registry.ParameterGenerationId.Value;

        // When: every caller-owned candidate buffer is overwritten.
        foreach (float[] source in fixture.Storage)
        {
            Array.Fill(source, 999F);
        }

        // Then: the registry's owned values and identity remain unchanged.
        Assert.Equal(captured, Values(registry, "input_projection.weight"));
        Assert.Equal(generation, registry.ParameterGenerationId.Value);
    }

    /// <summary>Verifies strided sources are copied in logical row-major order.</summary>
    [Fact]
    public void ShouldOwnContiguousLogicalCopyWhenSourceViewIsStrided()
    {
        // Given: a canonical candidate backed by a logically row-major strided view.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        float[] stridedStorage = [1F, 99F, 2F, 99F, 3F, 99F, 4F];
        TensorView strided = TensorView.Admit(
            stridedStorage,
            new TensorShape([2, 2]),
            [4, 2],
            0,
            7,
            [0, 1],
            new NormalizedLayoutTransform([0, 1], [1, 1]),
            ElementDType.Binary32
        );
        fixture.Candidates[0] = new InitialMatrixCandidate(fixture.Candidates[0].Name, strided);

        // When: the candidate set is adopted into the registry.
        ParameterRegistry registry = ParameterRegistry.CreateInitial(configuration, fixture.Candidates);

        // Then: the registry owns a distinct contiguous logical copy with the pinned identity.
        TensorView owned = registry[0].Tensor;
        Assert.Equal([1F, 2F, 3F, 4F], owned.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, owned.ViewClass);
        Assert.NotEqual(strided.StorageIdentity, owned.StorageIdentity);
        Assert.Equal(ExpectedFingerprint, registry.ParameterGenerationId.Value);
    }

    /// <summary>Verifies identity is deterministic and sensitive to exact fp32 bits.</summary>
    [Fact]
    public void ShouldChangeGenerationIdentityWhenOneMatrixBitChanges()
    {
        // Given: two identical candidate sets and one set with a single flipped value bit.
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture firstFixture = Candidates(configuration);
        CandidateFixture secondFixture = Candidates(configuration);
        CandidateFixture changedFixture = Candidates(configuration);
        int originalBits = BitConverter.SingleToInt32Bits(changedFixture.Storage[0][0]);
        changedFixture.Storage[0][0] = BitConverter.Int32BitsToSingle(originalBits ^ 1);

        // When: all three candidate sets are admitted independently.
        ParameterRegistry first = ParameterRegistry.CreateInitial(configuration, firstFixture.Candidates);
        ParameterRegistry second = ParameterRegistry.CreateInitial(configuration, secondFixture.Candidates);
        ParameterRegistry changed = ParameterRegistry.CreateInitial(configuration, changedFixture.Candidates);

        // Then: identical bits share an identity while the one-bit mutation changes it.
        Assert.Equal(1, originalBits ^ BitConverter.SingleToInt32Bits(changedFixture.Storage[0][0]));
        Assert.Equal(first.ParameterGenerationId, second.ParameterGenerationId);
        Assert.NotEqual(first.ParameterGenerationId, changed.ParameterGenerationId);
    }

    /// <summary>Verifies the strong generation type rejects noncanonical SHA-256 text.</summary>
    [Fact]
    public void ShouldRejectGenerationIdentityWhenTextIsNotCanonicalSha256()
    {
        // Given: representative generation identities with noncanonical SHA-256 text.
        string[] invalid = [new('0', 63), new('0', 65), new('A', 64), new('g', 64)];

        // When: each noncanonical identity is parsed.
        foreach (string value in invalid)
        {
            // Then: the strong generation type refuses the identity.
            Assert.Throws<ArgumentException>(() => ParameterGenerationId.Parse(value));
        }
    }
}

internal static class ParameterRegistryTestData
{
    internal const string ExpectedFingerprint = "494f8089d2fd77361967b3aed3dd77cc6aadbf4755c94ee512fa164b505dc18d";

    internal static ModelConfiguration Configuration(bool outputBias)
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias,
            rmsEpsilon: 1E-6
        );
    }

    internal static CandidateFixture Candidates(ModelConfiguration configuration)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        List<InitialMatrixCandidate> candidates = [with(plan.MatrixCount)];
        List<float[]> storage = [with(plan.MatrixCount)];
        float next = 1F;
        for (int matrixIndex = 0; matrixIndex < plan.MatrixCount; matrixIndex++)
        {
            ParameterShapeDescriptor descriptor = plan.GetMatrixDescriptor(matrixIndex);
            float[] values = new float[checked((int)descriptor.Shape.ElementCount)];
            for (int valueIndex = 0; valueIndex < values.Length; valueIndex++)
            {
                values[valueIndex] = next++;
            }

            storage.Add(values);
            candidates.Add(
                new InitialMatrixCandidate(
                    descriptor.Name,
                    TensorView.AdmitContiguous(values, descriptor.Shape, ElementDType.Binary32)
                )
            );
        }

        return new CandidateFixture(candidates, storage);
    }

    internal static string[] Names(ParameterRegistry registry)
    {
        string[] names = new string[registry.Count];
        for (int index = 0; index < registry.Count; index++)
        {
            names[index] = registry[index].Name.CanonicalName;
        }

        return names;
    }

    internal static float[] Values(ParameterRegistry registry, string name)
    {
        return registry.GetTensor(new ParameterName(name)).GetReadOnlyStorage<float>().ToArray();
    }

    internal static void AssertOwnedAndDistinct(ParameterRegistry registry, CandidateFixture fixture)
    {
        for (int entryIndex = 0; entryIndex < registry.Count; entryIndex++)
        {
            TensorView owned = registry[entryIndex].Tensor;
            Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, owned.ViewClass);
            foreach (InitialMatrixCandidate source in fixture.Candidates)
            {
                Assert.NotEqual(source.Tensor.StorageIdentity, owned.StorageIdentity);
            }

            for (int priorIndex = 0; priorIndex < entryIndex; priorIndex++)
            {
                Assert.NotEqual(registry[priorIndex].Tensor.StorageIdentity, owned.StorageIdentity);
            }
        }
    }
}

internal sealed record CandidateFixture(List<InitialMatrixCandidate> Candidates, List<float[]> Storage);
