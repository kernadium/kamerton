using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Verifies complete GRAPH-001 forward orchestration and cache binding.</summary>
public sealed class WhenTheEducationalGraphRunsForward
{
    private const string ElementaryFunctionRouteReason = "elementary_function_route_envelope";

    /// <summary>Checks the complete fp32 graph against its canonical one-block fixture.</summary>
    [Fact]
    public void ShouldMatchCanonicalOneBlockPathWhenExecutionIsFp32()
    {
        // Given: The asymmetric one-scalar canonical graph and input.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration();
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(configuration);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );
        TensorView input = EducationalGraphTestFixture.Binary32([2.0F], [1, 1]);

        // When: The complete residual graph evaluates once.
        GraphForwardResult result = GraphForward.Execute(
            configuration,
            EducationalGraphTestFixture.Workload(),
            compute,
            input,
            "batch-1",
            execution
        );

        // Then: Linear stores match exactly and the native exponential route stays within one ULP.
        BlockActivationRecord block = Assert.Single(result.ActivationCache.Blocks);
        AssertBits(result.Output, 0x40A0_0000U);
        AssertBits(block.Normalized, 0x3F7F_FFFEU);
        AssertBits(block.UpProjection, 0x3FFF_FFFEU);
        AssertBits(block.GateProjection, 0x403F_FFFEU);
        AssertWithinUlps(block.GatedActivation, 0x40B6_E4E9U, 1U);
        AssertWithinUlps(block.NextResidualStream, 0x41C6_E4E9U, 1U);
        AssertBits(result.ActivationCache.FinalNormalization.Normalized, 0x3F80_0000U);
        Assert.Equal("batch-1", result.ActivationCache.BatchIdentity.Value);
        Assert.Same(master.ParameterGenerationId, result.ActivationCache.ParameterGenerationId);
    }

    /// <summary>Pins mixed-precision round-in and every graph-store boundary.</summary>
    [Fact]
    public void ShouldMatchCanonicalOneBlockPathWhenExecutionIsBfloat16()
    {
        // Given: The same graph resolved to native bf16 compute storage.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration();
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(configuration);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Bfloat16Conformance
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );

        // When: The complete residual graph evaluates once.
        GraphForwardResult result = GraphForward.Execute(
            configuration,
            EducationalGraphTestFixture.Workload(),
            compute,
            EducationalGraphTestFixture.Binary32([2.0F], [1, 1]),
            "batch-1",
            execution
        );

        // Then: Every activation is stored in bf16 at the declared operation boundary.
        BlockActivationRecord block = Assert.Single(result.ActivationCache.Blocks);
        AssertBFloat16Bits(result.Output, 0x40A0);
        AssertBFloat16Bits(block.Normalized, 0x3F80);
        AssertBFloat16Bits(block.UpProjection, 0x4000);
        AssertBFloat16Bits(block.GateProjection, 0x4040);
        AssertBFloat16Bits(block.GatedActivation, 0x40B7);
        AssertBFloat16Bits(block.NextResidualStream, 0x41C7);
        AssertBFloat16Bits(result.ActivationCache.FinalNormalization.Normalized, 0x3F80);
    }

    /// <summary>
    /// Exercises the new graph store through prediction, retained forward and backward for both losses/heads.
    /// </summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, false, Label = "mse-bias-free")]
    [InlineData(LossIdentity.MeanSquaredError, true, Label = "mse-biased")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, false, Label = "ce-bias-free")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, true, Label = "ce-biased")]
    public void ShouldRetainOnlyRawGateWhenBFloat16GraphUsesCompoundSwiGlu(LossIdentity loss, bool outputBias)
    {
        // Given: Normalization rounds to one, so the raw projections are exactly three and minus four.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration(outputBias, outputWidth: 2);
        Dictionary<string, TensorView> primaries = [with(StringComparer.Ordinal)];
        foreach (ParameterRegistryEntry entry in EducationalGraphTestFixture.MasterParameters(configuration))
        {
            primaries.Add(entry.Name.CanonicalName, entry.Tensor);
        }
        primaries["blocks.00000000.up_projection.weight"] = EducationalGraphTestFixture.Binary32([3F], [1, 1]);
        primaries["blocks.00000000.gate_projection.weight"] = EducationalGraphTestFixture.Binary32([-4F], [1, 1]);
        ParameterRegistry master = ParameterRegistry.Capture(configuration, primaries);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Bfloat16Conformance
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );
        TensorView input = EducationalGraphTestFixture.Binary32([2F], [1, 1]);

        // When: The prediction and retained paths execute the same compound operator, then backward uses its raw cache.
        TensorView prediction = GraphForward.Predict(
            configuration,
            EducationalGraphTestFixture.Workload(loss),
            compute,
            input,
            "single-store",
            execution
        );
        GraphForwardResult forward = GraphForward.Execute(
            configuration,
            EducationalGraphTestFixture.Workload(loss),
            compute,
            input,
            "single-store",
            execution
        );
        TensorView target =
            loss == LossIdentity.MeanSquaredError
                ? EducationalGraphTestFixture.Binary32([0F, 0F], [1, 2])
                : EducationalGraphTestFixture.Unsigned32([0U], [1]);
        GraphBackwardResult backward = GraphBackward.Execute(
            configuration,
            EducationalGraphTestFixture.Workload(loss),
            master,
            compute,
            forward.ActivationCache,
            target,
            "single-store",
            execution
        );

        // Then: The graph publishes BE5D, not the old two-store BE5C, and retains no SiLU tensor member.
        BlockActivationRecord block = Assert.Single(forward.ActivationCache.Blocks);
        AssertBFloat16Bits(block.UpProjection, 0x4040);
        AssertBFloat16Bits(block.GateProjection, 0xC080);
        AssertBFloat16Bits(block.GatedActivation, 0xBE5D);
        Assert.DoesNotContain(typeof(BlockActivationRecord).GetProperties(), property =>
            property.Name.Contains("Silu", StringComparison.Ordinal)
        );
        Assert.Equal(
            prediction.GetReadOnlyStorage<BFloat16>().ToArray(),
            forward.Output.GetReadOnlyStorage<BFloat16>().ToArray()
        );
        Assert.Equal(ElementDType.Binary32, backward.Loss.ElementDType);
        Assert.Equal(master.Count, backward.GradientRegistry.Count);
        Assert.Throws<OperatorException>(() =>
            GraphBackward.Execute(
                configuration,
                EducationalGraphTestFixture.Workload(loss),
                master,
                compute,
                forward.ActivationCache,
                target,
                "single-store",
                execution
            )
        );
    }

    /// <summary>Verifies cache identity checks precede its atomic one-use transition.</summary>
    [Fact]
    public void ShouldAllowOnlyMatchingAuthorityWhenCacheIsConsumedOnce()
    {
        // Given: One completed forward result.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration();
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(configuration);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );
        GraphForwardResult result = GraphForward.Execute(
            configuration,
            EducationalGraphTestFixture.Workload(),
            ComputeParameterRegistry.Create(
                configuration,
                master,
                execution,
                new Model(configuration, execution.Profile)
            ),
            EducationalGraphTestFixture.Binary32([2.0F], [1, 1]),
            "batch-1",
            execution
        );

        // When: A mismatched claim is refused, followed by one matching claim.
        OperatorException mismatch = Assert.Throws<OperatorException>(() =>
            result.ActivationCache.Consume(
                master.ParameterGenerationId,
                BatchIdentity.Parse("batch-2"),
                execution.Profile
            )
        );
        result.ActivationCache.Consume(master.ParameterGenerationId, BatchIdentity.Parse("batch-1"), execution.Profile);
        OperatorException duplicate = Assert.Throws<OperatorException>(() =>
            result.ActivationCache.Consume(
                master.ParameterGenerationId,
                BatchIdentity.Parse("batch-1"),
                execution.Profile
            )
        );

        // Then: The mismatch does not consume authority, while reuse is a stale-cache failure.
        Assert.Equal(OperatorException.StaleOrMissingCache, mismatch.Code);
        Assert.Equal(OperatorException.StaleOrMissingCache, duplicate.Code);
    }

    /// <summary>Verifies graph input shape is bound to the configuration before evaluation.</summary>
    [Fact]
    public void ShouldRefuseInputWhenDimensionsDoNotMatchConfiguration()
    {
        // Given: A valid graph state and a wrong-width input.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration();
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(configuration);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );

        // When: Forward admission checks the input.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            GraphForward.Execute(
                configuration,
                EducationalGraphTestFixture.Workload(),
                ComputeParameterRegistry.Create(
                    configuration,
                    master,
                    execution,
                    new Model(configuration, execution.Profile)
                ),
                EducationalGraphTestFixture.Binary32([1.0F, 2.0F], [1, 2]),
                "batch-1",
                execution
            )
        );

        // Then: No partial graph result is exposed.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }

    /// <summary>Prevents shape-compatible configuration drift from reusing compute parameters.</summary>
    [Fact]
    public void ShouldRefuseComputeParametersWhenGraphSemanticsDiffer()
    {
        // Given: Compute parameters resolved for one RMS epsilon and an otherwise equal graph.
        ModelConfiguration original = EducationalGraphTestFixture.Configuration(rmsEpsilon: 1.0E-6);
        ModelConfiguration changed = EducationalGraphTestFixture.Configuration(rmsEpsilon: 1.0E-5);
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(original);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            original,
            master,
            execution,
            new Model(original, execution.Profile)
        );

        // When: A shape-compatible but semantically different graph tries to use that registry.
        ParameterRegistryException error = Assert.Throws<ParameterRegistryException>(() =>
            GraphForward.Execute(
                changed,
                EducationalGraphTestFixture.Workload(),
                compute,
                EducationalGraphTestFixture.Binary32([2.0F], [1, 1]),
                "batch-1",
                execution
            )
        );

        // Then: Evaluation refuses before producing any activation.
        Assert.Contains("graph configuration", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Accepts independently materialized configurations with identical graph values.</summary>
    [Fact]
    public void ShouldAcceptEquivalentConfigurationWhenMaterializedIndependently()
    {
        // Given: Compute parameters resolved from one configuration value and an independent equal value.
        ModelConfiguration resolved = EducationalGraphTestFixture.Configuration();
        ModelConfiguration equivalent = EducationalGraphTestFixture.Configuration();
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(resolved);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            resolved,
            master,
            execution,
            new Model(resolved, execution.Profile)
        );

        // When: The independent value drives forward evaluation and the original validates its cache.
        GraphForwardResult result = GraphForward.Execute(
            equivalent,
            EducationalGraphTestFixture.Workload(),
            compute,
            EducationalGraphTestFixture.Binary32([2.0F], [1, 1]),
            "batch-1",
            execution
        );
        result.ActivationCache.RequireStructure(resolved, EducationalGraphTestFixture.Workload());

        // Then: Value identity crosses both registry and cache boundaries without weakening drift checks.
        AssertBits(result.Output, 0x40A0_0000U);
    }

    private static void AssertBits(TensorView tensor, uint expected)
    {
        Assert.Equal(
            expected,
            BitConverter.SingleToUInt32Bits(Assert.Single(tensor.GetReadOnlyStorage<float>().ToArray()))
        );
    }

    private static void AssertBFloat16Bits(TensorView tensor, ushort expected)
    {
        Assert.Equal(
            expected,
            BitConverter.BFloat16ToUInt16Bits(Assert.Single(tensor.GetReadOnlyStorage<BFloat16>().ToArray()))
        );
    }

    private static void AssertWithinUlps(TensorView tensor, uint expected, uint maximumUlps)
    {
        uint actual = BitConverter.SingleToUInt32Bits(Assert.Single(tensor.GetReadOnlyStorage<float>().ToArray()));
        ulong distance = actual >= expected ? (ulong)actual - expected : (ulong)expected - actual;
        Assert.True(
            distance <= maximumUlps,
            $"{ElementaryFunctionRouteReason}: expected at most {maximumUlps} ULPs but observed {distance}."
        );
    }
}
