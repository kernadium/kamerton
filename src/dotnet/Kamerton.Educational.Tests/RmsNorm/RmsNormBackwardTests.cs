using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.RmsNorm;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.RmsNorm;

/// <summary>Verifies GRAPH-001 RMSNorm-backward equations and retained-statistic use.</summary>
public sealed class WhenRmsNormBackwardExecutes
{
    /// <summary>Discriminates local native arithmetic, not case1a's upstream trajectory or graph conformance.</summary>
    [Fact]
    public void ShouldDiscriminateScaleGradientCorruptionWhenActualNativeOperandsAreCaptured()
    {
        // Given: The existing two-block fixture shape and matrix candidates, with four BF16 rows.
        ModelConfiguration model = new(2, 3, 2, 2, 2, true, 1.0);
        WorkloadConfiguration workload = new(4, LossIdentity.MeanSquaredError);
        ParameterRegistry parameters = ParameterRegistry.CreateInitial(
            model,
            ParameterRegistryTestData.Candidates(model).Candidates
        );
        ValidatedExecutionConfiguration execution = BFloat16Execution();
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            model,
            parameters,
            execution,
            new Model(model, execution.Profile)
        );
        TensorView input = Binary32([0.25F, 0.5F, 0.5F, 0.25F, -0.25F, -0.5F, 0.75F, -0.25F], 4, 2);
        TensorView target = Binary32([0.5F, -0.5F, -0.5F, 0.5F, 0.25F, -0.25F, -0.25F, 0.25F], 4, 2);

        // When: One actual graph backward retains its own incoming derivatives and forward statistics.
        GraphForwardResult forward = GraphForward.Execute(model, workload, compute, input, "local-rms", execution);
        GraphBackwardResult backward = GraphBackward.Execute(
            model,
            workload,
            parameters,
            compute,
            forward.ActivationCache,
            target,
            "local-rms",
            execution,
            GraphDiagnosticCapture.NativeInspection
        );
        EducationalDiagnosticRuntimeEvidence evidence = Assert.IsType<EducationalDiagnosticRuntimeEvidence>(
            backward.DiagnosticEvidence
        );
        Assert.Same(forward.ActivationCache, evidence.ActivationCache);
        Assert.Same(backward.GradientRegistry, evidence.ParameterGradients);
        BlockActivationRecord block = evidence.ActivationCache!.Blocks[1];
        TensorView gradient = evidence.ParameterGradients!.GetTensor(
            new ParameterName("blocks.00000001.normalization_scale")
        );
        Assert.Equal(ElementDType.Binary32, gradient.ElementDType);
        Assert.Equal(new TensorShape([3]), gradient.Shape);
        uint[] originalBits =
        [
            .. gradient.GetReadOnlyStorage<float>().ToArray().Select(BitConverter.SingleToUInt32Bits),
        ];
        float actual = gradient.ReadValue<float>([2]);
        (double reference, double bound) = RmsNormBackwardTestEvidence.BoundCapturedScaleReduction(
            evidence.NormalizationOutputGradients![1],
            block.ResidualStream,
            block.InverseRootMeanSquare,
            3
        );

        // Then: Only this local reduction passes; a separate fixed 5% scalar corruption fails unchanged evidence.
        Assert.True(float.IsNormal(actual));
        double actualError = Math.Abs(actual - reference);
        Assert.InRange(Math.BitIncrement(actualError), 0.0, bound);
        float corrupted = (float)(actual * 1.05);
        double corruptedError = Math.Abs(corrupted - reference);
        Assert.True(Math.BitDecrement(corruptedError) > bound);
        Assert.Equal(
            originalBits,
            gradient.GetReadOnlyStorage<float>().ToArray().Select(BitConverter.SingleToUInt32Bits)
        );
        TestContext.Current.TestOutputHelper!.WriteLine(
            FormattableString.Invariant(
                $"native-local-only block=1 coordinate=2 actual={actual:R} bits={BitConverter.SingleToUInt32Bits(actual):x8} reference={reference:R} bound={bound:R} corrupted={corrupted:R}"
            )
        );
    }

    /// <summary>Checks one local reduction only after reproducing all retained case1a gradient bytes.</summary>
    [Fact]
    public void ShouldRejectOriginalCorruptionWhenRetainedCaseOperandsAreCaptured()
    {
        // Given: The exact retained MSE case1a inputs, not a replacement initialization or synthetic graph.
        ModelConfiguration model = new(64, 64, 170, 2, 64, true, Math.ScaleB(1.0, -20));
        WorkloadConfiguration workload = new(4, LossIdentity.MeanSquaredError);
        ValidatedExecutionConfiguration execution = BFloat16Execution();
        (ParameterRegistry parameters, TensorView input, TensorView target) = ReadRetainedCase(model, workload);
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            model,
            parameters,
            execution,
            new Model(model, execution.Profile)
        );

        // When: The existing native capture retains this run's actual normalizedGradient, residual and FP32 statistic.
        GraphForwardResult forward = GraphForward.Execute(
            model,
            workload,
            compute,
            input,
            "retained-case1a",
            execution
        );
        GraphBackwardResult backward = GraphBackward.Execute(
            model,
            workload,
            parameters,
            compute,
            forward.ActivationCache,
            target,
            "retained-case1a",
            execution,
            GraphDiagnosticCapture.NativeInspection
        );
        EducationalDiagnosticRuntimeEvidence evidence = Assert.IsType<EducationalDiagnosticRuntimeEvidence>(
            backward.DiagnosticEvidence
        );
        Assert.Same(forward.ActivationCache, evidence.ActivationCache);
        Assert.Same(backward.GradientRegistry, evidence.ParameterGradients);
        TensorPackRecord[] records = CaptureGradients(backward);
        byte[] gradients = TensorPackCodec.WriteTensorPack(records);
        string gradientsSha256 = Convert.ToHexStringLower(SHA256.HashData(gradients));

        // Then: All twelve arrays match the retained dotnet_educational process trajectory before any local arithmetic
        // claim.
        Assert.Equal(12, records.Length);
        Assert.Equal(296384, gradients.Length);
        Assert.Equal("c3ff0eea886c09a11648bb63e383969c3a0e002c9da959d25ac396a2de42bc7b", gradientsSha256);
        BlockActivationRecord block = evidence.ActivationCache!.Blocks[1];
        TensorView incoming = evidence.NormalizationOutputGradients![1];
        TensorView gradient = evidence.ParameterGradients!.GetTensor(
            new ParameterName("blocks.00000001.normalization_scale")
        );
        float actual = gradient.ReadValue<float>([2]);
        Assert.Equal(0x3A96_A958U, BitConverter.SingleToUInt32Bits(actual));
        (double reference, double bound) = RmsNormBackwardTestEvidence.BoundCapturedScaleReduction(
            incoming,
            block.ResidualStream,
            block.InverseRootMeanSquare,
            64
        );
        // Measured controls: original golden FP64-route stored value and original fixed 5% mutation, never refitted.
        float golden = BitConverter.UInt32BitsToSingle(0x3A8D_75DFU);
        float corrupted = BitConverter.UInt32BitsToSingle(0x3A94_8891U);
        double actualError = Math.Abs(actual - reference);
        double corruptedError = Math.Abs(corrupted - reference);
        Assert.InRange(Math.BitIncrement(actualError), 0.0, bound);
        Assert.True(Math.BitDecrement(corruptedError) > bound);
        Assert.Equal(0x3A96_A958U, BitConverter.SingleToUInt32Bits(gradient.ReadValue<float>([2])));
        TestContext.Current.TestOutputHelper!.WriteLine(
            FormattableString.Invariant(
                $"case1a native-local-only gradients_sha256={gradientsSha256} arrays={records.Length} block=1 coordinate=2 actual={actual:R} bits={BitConverter.SingleToUInt32Bits(actual):x8} reference={reference:R} bound={bound:R} actual_error={actualError:R} positive_margin={bound - actualError:R} corrupted={corrupted:R} corrupted_bits={BitConverter.SingleToUInt32Bits(corrupted):x8} corrupted_error={corruptedError:R} rejection_margin={corruptedError - bound:R} independent_golden={golden:R} independent_golden_gap={Math.Abs(actual - golden):R}"
            )
        );
        WriteOperands(incoming, block);
    }

    /// <summary>
    /// The retained case1a parameters, input and target, read through the ordinary authenticated readers.
    /// </summary>
    private static (ParameterRegistry Parameters, TensorView Input, TensorView Target) ReadRetainedCase(
        ModelConfiguration model,
        WorkloadConfiguration workload
    )
    {
        string requestPath = RmsNormBackwardTestEvidence.RepositoryRequestPath();
        ArtifactReference inputArtifact = RmsNormBackwardTestEvidence.RetainedArtifact("input", "logical_input");
        ArtifactReference targetArtifact = RmsNormBackwardTestEvidence.RetainedArtifact("target", "logical_target");
        ArtifactReference parameterArtifact = RmsNormBackwardTestEvidence.RetainedArtifact(
            "parameters",
            "initial_parameters"
        );
        ParameterRegistry parameters = ParameterRegistry.Capture(
            model,
            ForwardTensorInputs.ReadParameters(requestPath, parameterArtifact, model)
        );
        TensorView input = ForwardTensorInputs.ReadBatch(requestPath, inputArtifact, model, workload);
        TensorView target = ForwardTensorInputs.ReadBatch(requestPath, targetArtifact, model, workload);
        return (parameters, input, target);
    }

    /// <summary>Every parameter gradient of one backward as a TensorPack record, in registry order.</summary>
    private static TensorPackRecord[] CaptureGradients(GraphBackwardResult backward)
    {
        return
        [
            .. backward.GradientRegistry.Select(entry =>
                ForwardOperationTestContext.Floating(
                    entry.Name.CanonicalName,
                    entry.Tensor.Shape.Dimensions,
                    entry.Tensor.GetReadOnlyStorage<float>()
                )
            ),
        ];
    }

    /// <summary>Logs the three operands of the checked reduction for each example, with their exact bits.</summary>
    private static void WriteOperands(TensorView incoming, BlockActivationRecord block)
    {
        for (ulong batch = 0; batch < 4; batch++)
        {
            BFloat16 incomingValue = incoming.ReadValue<BFloat16>([batch, 2]);
            BFloat16 residualValue = block.ResidualStream.ReadValue<BFloat16>([batch, 2]);
            float inverseValue = block.InverseRootMeanSquare.ReadValue<float>([batch]);
            TestContext.Current.TestOutputHelper!.WriteLine(
                FormattableString.Invariant(
                    $"case1a operand batch={batch} incoming={(float)incomingValue:R} incoming_bits={BitConverter.BFloat16ToUInt16Bits(incomingValue):x4} residual={(float)residualValue:R} residual_bits={BitConverter.BFloat16ToUInt16Bits(residualValue):x4} inverse={inverseValue:R} inverse_bits={BitConverter.SingleToUInt32Bits(inverseValue):x8}"
                )
            );
        }
    }

    /// <summary>Verifies both gradients directly consume all supported noncanonical view classes.</summary>
    [Fact]
    public void ShouldEvaluateFreshGradientsWhenInputsUseNoncanonicalViews()
    {
        // Given: Logical inputs represented by transposed, offset-contiguous, and strided views.
        TensorView residual = Binary32([3F, 0F, 4F, 2F], 2, 2).TransposeRankTwo();
        TensorView scale = Binary32View([99F, 2F, 0.5F], [2], [1], 1, [0], [0]);
        TensorView resultGradient = Binary32View([1F, 2F, 99F, 3F, 4F], [2, 2], [3, 1], 0, [0, 1], [0, 1]);
        TensorView inverse = Binary32View([99F, 0.25F, 0.5F], [2], [1], 1, [0], [0]);

        // When: RMSNorm backward evaluates the retained fp32 inverse statistic.
        RmsNormBackwardResult result = RmsNormBackward.Execute(
            residual,
            scale,
            resultGradient,
            inverse,
            Binary32Execution()
        );

        // Then: Exact equations, view coverage, and fresh ownership are preserved.
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, residual.ViewClass);
        Assert.Equal(TensorViewClass.OffsetContiguous, scale.ViewClass);
        Assert.Equal(TensorViewClass.StridedNoncontiguous, resultGradient.ViewClass);
        Assert.Equal(TensorViewClass.OffsetContiguous, inverse.ViewClass);
        Assert.Equal([0.265625F, -0.0625F, 3F, 0.5F], result.InputGradient.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal([0.75F, 6F], result.NormalizationScaleGradient.GetReadOnlyStorage<float>().ToArray());
        AssertFreshAndMutuallyNonaliasing(result, residual, scale, resultGradient, inverse);
    }

    /// <summary>Verifies bf16 activation gradients and fp32 normalization-scale gradients.</summary>
    [Fact]
    public void ShouldStoreOnlyInputGradientAsBFloat16WhenProfileIsResolved()
    {
        // Given: Exactly representable bf16 operands and an fp32 retained inverse statistic.
        TensorView residual = BFloat16Tensor([3F, 4F, 0F, 2F], 2, 2);
        TensorView scale = BFloat16Tensor([2F, 0.5F], 2);
        TensorView resultGradient = BFloat16Tensor([1F, 2F, 3F, 4F], 2, 2);
        TensorView inverse = Binary32([0.25F, 0.5F], 2);

        // When: RMSNorm backward executes under the bf16 profile.
        RmsNormBackwardResult result = RmsNormBackward.Execute(
            residual,
            scale,
            resultGradient,
            inverse,
            BFloat16Execution()
        );

        // Then: Input-gradient bits are bf16 and the parameter gradient remains fp32.
        Assert.Equal(ElementDType.BFloat16, result.InputGradient.ElementDType);
        Assert.Equal(
            [0x3E88, 0xBD80, 0x4040, 0x3F00],
            result
                .InputGradient.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.Equal(ElementDType.Binary32, result.NormalizationScaleGradient.ElementDType);
        Assert.Equal([0.75F, 6F], result.NormalizationScaleGradient.GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies the normalization-scale reduction is never rounded to bf16 per add.</summary>
    [Fact]
    public void ShouldAccumulateScaleGradientInBinary32WhenInputsUseBFloat16()
    {
        // Given: A KAT whose exact fp32 dot differs from per-add bf16 rounding.
        TensorView residual = BFloat16Bits([0x4014, 0xBFB7, 0xBF5C], 3, 1);
        TensorView scale = BFloat16Tensor([1F], 1);
        TensorView resultGradient = BFloat16Bits([0xBDF7, 0xBE75, 0x3DE4], 3, 1);
        TensorView inverse = Binary32([1F, 1F, 1F], 3);

        // When: RMSNorm backward executes its normalization-scale reduction.
        RmsNormBackwardResult result = RmsNormBackward.Execute(
            residual,
            scale,
            resultGradient,
            inverse,
            BFloat16Execution()
        );

        // Then: The fp32 parameter-gradient store retains the unrounded accumulator bits.
        Assert.Equal(
            0xBD05_2800U,
            BitConverter.SingleToUInt32Bits(result.NormalizationScaleGradient.GetReadOnlyStorage<float>()[0])
        );
    }

    /// <summary>Verifies all RMSNorm-backward dimensions are coupled.</summary>
    [Fact]
    public void ShouldRejectWhenRmsNormDimensionsDiffer()
    {
        // Given: A retained inverse statistic with the wrong batch dimension.
        TensorView residual = Binary32([1F, 2F, 3F, 4F], 2, 2);
        TensorView scale = Binary32([1F, 1F], 2);
        TensorView resultGradient = Binary32([1F, 1F, 1F, 1F], 2, 2);
        TensorView inverse = Binary32([1F], 1);

        // When: RMSNorm backward validates its complete shape relation.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            RmsNormBackward.Execute(residual, scale, resultGradient, inverse, Binary32Execution())
        );

        // Then: The stable dimension-mismatch identity is returned.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
    }

    /// <summary>Verifies rank errors remain distinct from dimension errors.</summary>
    [Fact]
    public void ShouldRejectWhenAnyRmsNormInputHasWrongRank()
    {
        // Given: A rank-one residual stream.
        TensorView residual = Binary32([1F, 2F], 2);
        TensorView scale = Binary32([1F, 1F], 2);
        TensorView resultGradient = Binary32([1F, 1F], 1, 2);
        TensorView inverse = Binary32([1F], 1);

        // When: RMSNorm backward validates input ranks.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            RmsNormBackward.Execute(residual, scale, resultGradient, inverse, Binary32Execution())
        );

        // Then: The stable rank-mismatch identity is returned.
        Assert.Equal(OperatorException.RankMismatch, error.Code);
    }

    /// <summary>Verifies the retained inverse statistic is always stored as fp32.</summary>
    [Fact]
    public void ShouldRejectWhenRetainedInverseUsesComputeStorage()
    {
        // Given: Bf16 activations paired with an incorrectly narrowed retained statistic.
        TensorView residual = BFloat16Tensor([1F], 1, 1);
        TensorView scale = BFloat16Tensor([1F], 1);
        TensorView resultGradient = BFloat16Tensor([1F], 1, 1);
        TensorView inverse = BFloat16Tensor([1F], 1);

        // When: RMSNorm backward binds its retained-statistic storage contract.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            RmsNormBackward.Execute(residual, scale, resultGradient, inverse, BFloat16Execution())
        );

        // Then: Silent narrowing of the fp32 cache is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    private static void AssertFreshAndMutuallyNonaliasing(RmsNormBackwardResult result, params TensorView[] inputs)
    {
        Assert.All(inputs, input => Assert.NotEqual(input.StorageIdentity, result.InputGradient.StorageIdentity));
        Assert.All(inputs, input =>
            Assert.NotEqual(input.StorageIdentity, result.NormalizationScaleGradient.StorageIdentity)
        );
        Assert.NotEqual(result.InputGradient.StorageIdentity, result.NormalizationScaleGradient.StorageIdentity);
    }
}

/// <summary>Shared fixed-input references and same-operand bound for the two native RMS tests in this file.</summary>
file static class RmsNormBackwardTestEvidence
{
    internal static string RepositoryRequestPath()
    {
        DirectoryInfo? candidate = new(AppContext.BaseDirectory);
        while (candidate is not null)
        {
            if (File.Exists(Path.Combine(candidate.FullName, "src", "dotnet", "Kamerton.slnx")))
            {
                string? configured = Environment.GetEnvironmentVariable("KAMERTON_ANSWERS_ROOT");
                if (configured is null)
                {
                    return Path.Combine(candidate.FullName, "request.json");
                }

                if (!Path.IsPathFullyQualified(configured) || !Directory.Exists(configured))
                {
                    throw new DirectoryNotFoundException(
                        "KAMERTON_ANSWERS_ROOT must select an existing absolute answer root."
                    );
                }

                return Path.Combine(configured, "request.json");
            }

            candidate = candidate.Parent;
        }

        throw new DirectoryNotFoundException("The repository marker is not an ancestor of the test binary.");
    }

    internal static ArtifactReference RetainedArtifact(string name, string role)
    {
        RetainedSelftestArtifact manifest = SelftestFixtureInventory.Current.ReadCaseManifest("1a", "bf16");
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifest.CopyBytes(),
            manifest.ByteCount,
            manifest.Identity.Sha256,
            SelftestFixtureInventory.Current.ReadObject
        );
        ArtifactReference identity = fixture.ReadTensorPack(role).Identity;
        return identity with { Name = name, Path = "docs/evidence/goldens/v1/" + identity.Path };
    }

    internal static (double Reference, double Bound) BoundCapturedScaleReduction(
        TensorView incoming,
        TensorView residual,
        TensorView inverse,
        ulong modelWidth
    )
    {
        Assert.Equal(ElementDType.BFloat16, incoming.ElementDType);
        Assert.Equal(ElementDType.BFloat16, residual.ElementDType);
        Assert.Equal(ElementDType.Binary32, inverse.ElementDType);
        Assert.Equal(new TensorShape([4, modelWidth]), incoming.Shape);
        Assert.Equal(incoming.Shape, residual.Shape);
        Assert.Equal(new TensorShape([4]), inverse.Shape);
        double reference = 0.0;
        double absoluteSumUpper = 0.0;
        float nativePartial = 0.0F;
        for (ulong batch = 0; batch < 4; batch++)
        {
            float incomingValue = (float)incoming.ReadValue<BFloat16>([batch, 2]);
            float residualValue = (float)residual.ReadValue<BFloat16>([batch, 2]);
            float inverseValue = inverse.ReadValue<float>([batch]);
            Assert.Equal(
                0U,
                (BitConverter.SingleToUInt32Bits(incomingValue) | BitConverter.SingleToUInt32Bits(residualValue))
                    & 0xFFFFU
            );
            Assert.True(float.IsNormal(incomingValue) && float.IsNormal(residualValue) && float.IsNormal(inverseValue));
            Assert.InRange(Math.Abs((double)incomingValue * residualValue), Math.ScaleB(1.0, -126), float.MaxValue);
            float product = incomingValue * residualValue;
            Assert.True(float.IsNormal(product));
            product *= inverseValue;
            Assert.True(float.IsNormal(product));
            Assert.InRange(Math.Abs((double)nativePartial + product), Math.ScaleB(1.0, -126), float.MaxValue);
            nativePartial += product;
            Assert.True(float.IsNormal(nativePartial));
            // BF16(8 bits) * BF16(8) * FP32(24) needs at most 40 bits: exact binary64 products.
            double term = (double)incomingValue * residualValue * inverseValue;
            Assert.True(double.IsNormal(term));
            Assert.InRange(Math.Abs(term), Math.ScaleB(1.0, -126), float.MaxValue);
            reference += term;
            Assert.True(double.IsNormal(reference));
            absoluteSumUpper = Math.BitIncrement(absoluteSumUpper + Math.Abs(term));
        }

        // Batch order: two FP32 products and at most three inexact adds per term; 0 + term is exact.
        double unit32 = Math.ScaleB(1.0, -24);
        double unit64 = Math.ScaleB(1.0, -53);
        double gamma32 = Math.BitIncrement(5 * unit32 / (1 - (5 * unit32)));
        double gamma64 = Math.BitIncrement(3 * unit64 / (1 - (3 * unit64)));
        double arithmetic = Math.BitIncrement(gamma32 * absoluteSumUpper);
        double referenceError = Math.BitIncrement(gamma64 * absoluteSumUpper);
        double magnitude = Math.BitIncrement(Math.Abs(reference) + referenceError);
        // Native Store is an FP32 identity; one additional RNE store allowance is conservative.
        double store = Math.BitIncrement(unit32 * Math.BitIncrement(magnitude + arithmetic));
        return (reference, Math.BitIncrement(Math.BitIncrement(arithmetic + store) + referenceError));
    }
}
