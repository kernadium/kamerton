using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies one independent nonfresh AdamW32 record and wire known answer.</summary>
public sealed class OptimizerStateNonfreshKnownAnswerTests
{
    private const string ExpectedSha256 = "35a9bb7d64027a5ac67252199851fe36303d985e4eea5b184cb8415196d1b68c";

    /// <summary>Verifies nonuniform moments and nonzero age state match canonical bytes.</summary>
    [Fact]
    public void ShouldMatchIndependentKnownAnswerWhenNonfreshAdamW32StateIsEncoded()
    {
        // Given: A complete AdamW32 state with nonuniform dyadic moments and update count 37
        ModelConfiguration model = OptimizerStateRecordTestFixture.SmallModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = CreateNonfreshState(plan);

        // When: Semantic records are encoded and decoded into physical TensorPack order
        TensorPackRecord[] semanticRecords = OptimizerStateRecords.CreateRecords(plan, state);
        byte[] encoded = TensorPackCodec.WriteTensorPack(semanticRecords);
        TensorPackRecord[] physicalRecords = TensorPackCodec.ReadTensorPack(
            encoded,
            ExpectedSha256,
            OptimizerStateResourceBudget.Derive(plan, OptimizerVariant.AdamW32)
        );
        OptimizerState reconstructed = OptimizerStateRecords.CreateCandidateFromRecords(
            plan,
            OptimizerVariant.AdamW32,
            state.ParameterGenerationId,
            physicalRecords
        );

        // Then: Both orders, representative fp32 bytes, receipt, digest, and replay are exact
        Assert.Equal(ExpectedSemanticNames(), semanticRecords.Select(RecordName));
        Assert.Equal(ExpectedPhysicalNames(), physicalRecords.Select(RecordName));
        Assert.Equal(352, physicalRecords.Sum(RecordPayloadLength));
        Assert.Equal(2512, encoded.Length);
        Assert.Equal(ExpectedSha256, TensorPackCodec.HashTensorPack(encoded));
        AssertPayloadHex(semanticRecords, "input_projection.weight.first_moment", "0000803e0000903e0000a03e0000b03e");
        AssertPayloadHex(semanticRecords, "input_projection.weight.second_moment", "0000003f0000103f0000203f0000303f");
        AssertPayloadHex(
            semanticRecords,
            "blocks.00000000.down_projection.weight.first_moment",
            "0000a03f0000a43f0000a83f0000ac3f0000b03f0000b43f"
        );
        AssertPayloadHex(
            semanticRecords,
            "optimizer_state.first_beta_product",
            "0000803f0000703f0000603f0000503f0000403f0000303f0000203f" + "0000103f0000003f0000e03e0000c03e"
        );
        AssertPayloadHex(
            semanticRecords,
            "optimizer_state.second_beta_product",
            "0000003f0000f03e0000e03e0000d03e0000c03e0000b03e0000a03e" + "0000903e0000803e0000603e0000403e"
        );
        AssertPayloadHex(semanticRecords, "optimizer_state.update_count", "2500000000000000");
        Assert.Equal(37UL, reconstructed.CohortAges.UpdateCount);
        Assert.Equal(encoded, OptimizerStateRecordTestFixture.Encode(plan, reconstructed));
    }

    private static OptimizerState CreateNonfreshState(ParameterShapePlan plan)
    {
        OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[plan.Count];
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = plan[parameterIndex];
            int elementCount = checked((int)descriptor.Shape.ElementCount);
            float[] first = new float[elementCount];
            float[] second = new float[elementCount];
            for (int elementIndex = 0; elementIndex < elementCount; elementIndex++)
            {
                first[elementIndex] = ((parameterIndex + 1) * 0.25F) + (elementIndex * 0.03125F);
                second[elementIndex] = ((parameterIndex + 1) * 0.5F) + (elementIndex * 0.0625F);
            }

            entries[parameterIndex] = new OptimizerParameterMomentState(
                descriptor.Name,
                Binary32MomentStorage.CreateAuthenticated(descriptor.Shape, OptimizerMomentKind.First, first),
                Binary32MomentStorage.CreateAuthenticated(descriptor.Shape, OptimizerMomentKind.Second, second)
            );
        }

        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateAuthenticated(
            cohortCount: 11,
            [1.0F, 0.9375F, 0.875F, 0.8125F, 0.75F, 0.6875F, 0.625F, 0.5625F, 0.5F, 0.4375F, 0.375F],
            [0.5F, 0.46875F, 0.4375F, 0.40625F, 0.375F, 0.34375F, 0.3125F, 0.28125F, 0.25F, 0.21875F, 0.1875F],
            updateCount: 37
        );
        return OptimizerState.CreateAuthenticated(
            AdamWVariant.From(OptimizerVariant.AdamW32).CreatePayload(plan, entries),
            ages,
            OptimizerParameterGenerationId.Parse(new string('1', 64))
        );
    }

    private static string[] ExpectedSemanticNames()
    {
        return
        [
            "input_projection.weight.first_moment",
            "input_projection.weight.second_moment",
            "blocks.00000000.normalization_scale.first_moment",
            "blocks.00000000.normalization_scale.second_moment",
            "blocks.00000000.up_projection.weight.first_moment",
            "blocks.00000000.up_projection.weight.second_moment",
            "blocks.00000000.gate_projection.weight.first_moment",
            "blocks.00000000.gate_projection.weight.second_moment",
            "blocks.00000000.down_projection.weight.first_moment",
            "blocks.00000000.down_projection.weight.second_moment",
            "final_normalization.normalization_scale.first_moment",
            "final_normalization.normalization_scale.second_moment",
            "output_projection.weight.first_moment",
            "output_projection.weight.second_moment",
            "output_projection.bias.first_moment",
            "output_projection.bias.second_moment",
            "optimizer_state.first_beta_product",
            "optimizer_state.second_beta_product",
            "optimizer_state.update_count",
        ];
    }

    private static string[] ExpectedPhysicalNames()
    {
        return
        [
            "blocks.00000000.down_projection.weight.first_moment",
            "blocks.00000000.down_projection.weight.second_moment",
            "blocks.00000000.gate_projection.weight.first_moment",
            "blocks.00000000.gate_projection.weight.second_moment",
            "blocks.00000000.normalization_scale.first_moment",
            "blocks.00000000.normalization_scale.second_moment",
            "blocks.00000000.up_projection.weight.first_moment",
            "blocks.00000000.up_projection.weight.second_moment",
            "final_normalization.normalization_scale.first_moment",
            "final_normalization.normalization_scale.second_moment",
            "input_projection.weight.first_moment",
            "input_projection.weight.second_moment",
            "optimizer_state.first_beta_product",
            "optimizer_state.second_beta_product",
            "optimizer_state.update_count",
            "output_projection.bias.first_moment",
            "output_projection.bias.second_moment",
            "output_projection.weight.first_moment",
            "output_projection.weight.second_moment",
        ];
    }

    private static void AssertPayloadHex(IEnumerable<TensorPackRecord> records, string name, string expectedHex)
    {
        TensorPackRecord record = records.Single(candidate => candidate.Name == name);
        Assert.Equal(expectedHex, Convert.ToHexString(record.Payload).ToLowerInvariant());
    }

    private static int RecordPayloadLength(TensorPackRecord record)
    {
        return record.Payload.Length;
    }

    private static string RecordName(TensorPackRecord record)
    {
        return record.Name;
    }
}
