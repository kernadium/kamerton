using System;
using System.Buffers.Binary;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer.State;

/// <summary>Verifies physical optimizer records preserve state or refuse the complete candidate.</summary>
public sealed class WhenOptimizedOptimizerRecordsAreAdmitted
{
    /// <summary>Verifies nonfresh moments, ages, and generation survive without caller aliases.</summary>
    /// <param name="hybrid">Whether the state uses blockwise q8 for eligible matrices.</param>
    /// <param name="inputWidth">The width selecting binary32, full q8, or partial q8 storage.</param>
    [Theory]
    [InlineData(false, 2, Label = "adamw32")]
    [InlineData(true, 2048, Label = "q8-full-block")]
    [InlineData(true, 2049, Label = "q8-partial-block")]
    public void ShouldPreserveExactNonfreshStateWhenPhysicalRecordsAreReconstructed(bool hybrid, int inputWidth)
    {
        // Given: A real completed update with nonzero moments and advanced cohort products.
        ParameterShapePlan plan = ParameterShapePlan.Create(
            OptimizerFacadeTestContext.Model(inputWidth: inputWidth, outputBias: true)
        );
        OptimizerConfiguration optimizer = Configuration(hybrid);
        OptimizerTestParameterSource parameters = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState fresh = OptimizerStateFactory.Create(optimizer, plan, parameters);
        OptimizerStepCandidate updated = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                parameters,
                new OptimizerTestGradientSource(plan, parameters.GenerationId),
                fresh,
                FreezeSelection.Create(OptimizerCohortLayout.Create(plan), [])
            ),
            new OptimizerTestParameterTransaction(plan, parameters)
        );
        byte[] expected = Encode(plan, updated.OptimizerState);
        TensorPackRecord[] records = Decode(plan, optimizer.OptimizerVariant, expected);

        // When: The physical member is restored before caller-owned buffers are replaced.
        OptimizerState restored = OptimizerStateRecords.CreateCandidateFromRecords(
            plan,
            optimizer.OptimizerVariant,
            updated.ParameterSource.GenerationId,
            records
        );
        records[0] = new TensorPackRecord("caller.replacement", ElementDType.Unsigned8, [1], [0]);
        byte[] detachedWire = Encode(plan, restored);
        detachedWire[0] ^= byte.MaxValue;

        // Then: Every serialized moment and age bit is unchanged and generations remain separate.
        Assert.Equal(expected, Encode(plan, restored));
        Assert.Equal(updated.ParameterSource.GenerationId, restored.ParameterGenerationId);
        Assert.Equal(1UL, restored.CohortAges.UpdateCount);
        Assert.Equal(0UL, fresh.CohortAges.UpdateCount);
        Assert.Equal(OptimizerFacadeTestContext.InitialGeneration, fresh.ParameterGenerationId.Value);
        Assert.NotSame(updated.OptimizerState.Payload[0].FirstMoment, restored.Payload[0].FirstMoment);
        Assert.Equal(1.0F, parameters.GetValue(0, 0));
        if (hybrid)
        {
            BlockwiseQ8MomentStorage moment = Assert.IsType<BlockwiseQ8MomentStorage>(restored.Payload[0].FirstMoment);
            Assert.Equal(byte.MaxValue, moment.Codes[0]);
            Assert.True(moment.Scales[0] > 0.0F);
        }
        else
        {
            Binary32MomentStorage moment = Assert.IsType<Binary32MomentStorage>(restored.Payload[0].FirstMoment);
            Assert.True(moment.Values[0] > 0.0F);
        }
    }

    /// <summary>Verifies malformed inventories never expose a partially reconstructed state.</summary>
    /// <param name="mutation">The independent physical inventory violation.</param>
    [Theory]
    [InlineData("missing", Label = "missing-record")]
    [InlineData("extra", Label = "extra-record")]
    [InlineData("null", Label = "missing-member")]
    [InlineData("order", Label = "physical-order")]
    [InlineData("name", Label = "canonical-name")]
    [InlineData("dtype", Label = "storage-dtype")]
    [InlineData("shape", Label = "exact-shape")]
    public void ShouldPreserveSourceStateWhenPhysicalInventoryIsInvalid(string mutation)
    {
        // Given: Exact fresh records with one changed physical contract field.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerState state = Fresh(plan, hybrid: false);
        byte[] before = Encode(plan, state);
        TensorPackRecord[] records = Decode(plan, state.OptimizerVariant, before);
        TensorPackRecord first = records[0];
        records = mutation switch
        {
            "missing" => records[1..],
            "extra" => [.. records, first],
            _ => records,
        };
        if (mutation == "order")
        {
            (records[0], records[1]) = (records[1], records[0]);
        }
        else if (mutation == "null")
        {
            records[0] = null!;
        }
        else if (mutation is "name" or "dtype" or "shape")
        {
            records[0] = new TensorPackRecord(
                mutation == "name" ? "foreign.record" : first.Name,
                mutation == "dtype" ? ElementDType.Unsigned8 : first.DType,
                mutation is "dtype" or "shape"
                    ? [(ulong)(first.Payload.Length / (mutation == "dtype" ? 1 : sizeof(float)))]
                    : first.Dimensions,
                first.Payload
            );
        }

        // When: Physical-record admission authenticates the complete inventory.
        Assert.Throws<OptimizerException>(() =>
            OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                state.OptimizerVariant,
                state.ParameterGenerationId,
                records
            )
        );

        // Then: No mutation reaches the original state or its generation binding.
        Assert.Equal(before, Encode(plan, state));
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
        Assert.Equal(OptimizerFacadeTestContext.InitialGeneration, state.ParameterGenerationId.Value);
    }

    /// <summary>Verifies stored moment and cohort domains are authenticated before reconstruction.</summary>
    /// <param name="suffix">The stored record suffix whose payload is replaced.</param>
    /// <param name="word">The exact malformed binary32 word or q8 code.</param>
    /// <param name="hybrid">Whether the record belongs to hybrid q8 storage.</param>
    /// <param name="nonFinite">Whether refusal retains nonfinite classification.</param>
    [Theory]
    [InlineData(".first_moment", 0x7FC0_0000U, false, true, Label = "nan-first-moment")]
    [InlineData(".second_moment", 0xBF80_0000U, false, false, Label = "negative-second-moment")]
    [InlineData("first_beta_product", 0x4000_0000U, false, false, Label = "beta-product-above-one")]
    [InlineData("second_beta_product", 0x7F80_0000U, false, true, Label = "infinite-beta-product")]
    [InlineData(".first_moment.moment_scale", 0x8000_0000U, true, false, Label = "negative-zero-q8-scale")]
    [InlineData(".second_moment.moment_scale", 0x7FC0_0000U, true, true, Label = "nan-q8-scale")]
    [InlineData(".first_moment.moment_code", 0U, true, false, Label = "noncanonical-q8-zero")]
    public void ShouldRefuseMalformedStoredValuesWhenRecordsHaveValidInventory(
        string suffix,
        uint word,
        bool hybrid,
        bool nonFinite
    )
    {
        // Given: A complete physical inventory with one invalid numeric representation.
        ParameterShapePlan plan = ParameterShapePlan.Create(
            hybrid ? OptimizerFacadeTestContext.HybridModel() : OptimizerFacadeTestContext.Model()
        );
        OptimizerState state = Fresh(plan, hybrid);
        byte[] before = Encode(plan, state);
        TensorPackRecord[] records = Decode(plan, state.OptimizerVariant, before);
        int index = Array.FindIndex(records, record => record.Name.EndsWith(suffix, StringComparison.Ordinal));
        Assert.True(index >= 0);
        TensorPackRecord record = records[index];
        byte[] payload = record.Payload.ToArray();
        if (record.DType == ElementDType.Unsigned8)
        {
            payload[0] = checked((byte)word);
        }
        else
        {
            BinaryPrimitives.WriteUInt32LittleEndian(payload, word);
        }
        records[index] = new TensorPackRecord(record.Name, record.DType, record.Dimensions, payload);

        // When: The real restore path admits moments and cohort products.
        void Restore()
        {
            _ = OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                state.OptimizerVariant,
                state.ParameterGenerationId,
                records
            );
        }
        if (nonFinite)
        {
            Assert.Equal("non_finite", Assert.Throws<NonFiniteException>(Restore).Code);
        }
        else
        {
            Assert.Throws<OptimizerException>(Restore);
        }

        // Then: Refusal leaves the authenticated original representation byte-exact.
        Assert.Equal(before, Encode(plan, state));
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
    }

    private static OptimizerConfiguration Configuration(bool hybrid)
    {
        return hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer();
    }

    private static OptimizerState Fresh(ParameterShapePlan plan, bool hybrid)
    {
        return OptimizerStateFactory.Create(
            Configuration(hybrid),
            plan,
            new OptimizerTestParameterSource(plan, OptimizerFacadeTestContext.InitialGeneration, 1.0F)
        );
    }

    private static byte[] Encode(ParameterShapePlan plan, OptimizerState state)
    {
        return TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, state));
    }

    private static TensorPackRecord[] Decode(ParameterShapePlan plan, OptimizerVariant variant, byte[] wire)
    {
        return TensorPackCodec.ReadTensorPack(
            wire,
            TensorPackCodec.HashTensorPack(wire),
            OptimizerStateResourceBudget.Derive(plan, variant)
        );
    }
}
