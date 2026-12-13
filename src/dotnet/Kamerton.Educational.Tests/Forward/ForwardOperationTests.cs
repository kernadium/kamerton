using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Runner;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>
/// Spec-derived forward assertions at the actual executable boundary, without native-math expectations.
/// </summary>
public sealed class ForwardOperationTests
{
    /// <summary>Zero trunk/head matrices make GRAPH-001's optional affine bias independently observable.</summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-linear")]
    [InlineData(true, false, Label = "fp32-affine")]
    [InlineData(false, true, Label = "bf16-linear")]
    [InlineData(true, true, Label = "bf16-affine")]
    public async Task ShouldPublishOnlyPredictionWhenNoLossOrCacheIsDeclared(bool bias, bool bfloat16)
    {
        // Given: Authenticated FP32 weights with zero projections and an explicitly selected output bias.
        using ForwardOperationTestContext context = new(bias, bfloat16: bfloat16);

        // When: The shipped executable performs ordinary forward, without a target or retained-cache declaration.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: The optional bias broadcasts across B=2 rows, in the exact selected storage dtype.
        RequireSuccess(context, result, 1);
        TensorPackRecord output = context.ReadOutput("output");
        Assert.Equal(bfloat16 ? ElementDType.BFloat16 : ElementDType.Binary32, output.DType);
        Assert.Equal(new ulong[] { 2, 2 }, output.Dimensions.ToArray());
        float[] expected = bias ? [0.5F, -0.25F, 0.5F, -0.25F] : new float[4];
        Assert.Equal(expected, ForwardOperationTestContext.Values(output));
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
        Assert.False(File.Exists(context.OutputPath("loss")));
        context.RequireUnchangedInputs();
    }

    /// <summary>MSE divides by B*O, while stabilized cross-entropy divides by B and consumes uint32 targets.</summary>
    [Theory]
    [InlineData(false, false, false, Label = "fp32-linear-mse")]
    [InlineData(true, false, false, Label = "fp32-affine-mse")]
    [InlineData(false, true, false, Label = "fp32-linear-cross-entropy")]
    [InlineData(true, true, false, Label = "fp32-affine-cross-entropy")]
    [InlineData(false, false, true, Label = "bf16-linear-mse")]
    [InlineData(true, false, true, Label = "bf16-affine-mse")]
    [InlineData(false, true, true, Label = "bf16-linear-cross-entropy")]
    [InlineData(true, true, true, Label = "bf16-affine-cross-entropy")]
    public async Task ShouldPublishSeparateScalarLossWhenTargetAndLossAreDeclared(
        bool bias,
        bool crossEntropy,
        bool bfloat16
    )
    {
        // Given: A two-row graph whose closed-form prediction is either zero or the configured bias.
        using ForwardOperationTestContext context = new(
            bias,
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError,
            bfloat16
        );

        // When: Ordinary forward consumes the loss-specific authenticated source target.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: Loss is a separate FP32 scalar with the GRAPH-001 reduction, never embedded into output.
        RequireSuccess(context, result, 2);
        Assert.Equal(new ulong[] { 2, 2 }, context.ReadOutput("output").Dimensions.ToArray());
        TensorPackRecord loss = context.ReadOutput("loss");
        Assert.Equal(ElementDType.Binary32, loss.DType);
        Assert.Empty(loss.Dimensions.ToArray());
        double expected =
            crossEntropy ? Math.Log(1.0 + Math.Exp(bias ? -0.75 : 0.0))
            : bias ? 0.15625
            : 0.25;
        // Tolerance: 1e-7 covers the FP32 scalar rounding against this double-precision closed form.
        double scalarError = Math.Abs(ForwardOperationTestContext.Values(loss)[0] - expected);
        Assert.True(
            scalarError <= 1.0E-7,
            $"FP32 scalar rounding must stay within 1e-7 of the closed form; error={scalarError:R}."
        );
        context.RequireUnchangedInputs();
    }

    /// <summary>A supplied target's source identity survives its single declared BF16 conversion.</summary>
    [Fact]
    public async Task ShouldUseTheDeclaredTargetStoreWhenBfloat16LossIsRequested()
    {
        // Given: Targets just above 0.5 whose direct BF16 store equals the fixed prediction.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError, bfloat16: true);
        context.WritePack(
            "target",
            [ForwardOperationTestContext.Floating("target", [2, 2], [0.5001F, -0.25F, 0.5001F, -0.25F])]
        );
        context.SaveRequest();

        // When: The process evaluates the requested MSE without a cache.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: Rounding the target once gives exact zero loss, while the original authenticated bytes remain
        // untouched.
        RequireSuccess(context, result, 2);
        Assert.Equal(0.0F, ForwardOperationTestContext.Values(context.ReadOutput("loss"))[0]);
        context.RequireUnchangedInputs();
    }

    /// <summary>
    /// A nonzero one-dimensional SwiGLU block makes every graph stage observable without golden authority.
    /// </summary>
    [Theory]
    [InlineData(1.0F, Label = "input-one")]
    [InlineData(2.0F, Label = "input-two")]
    public async Task ShouldEvaluateTheResidualGraphWhenCallerParametersAreNonzero(float inputValue)
    {
        // Given: B=2 scalar rows with distinct source inputs, epsilon=3, projection=1, other weights=2, and scales=1.
        using ForwardOperationTestContext context = new(bias: false);
        foreach (string field in new[] { "input_width", "model_width", "intermediate_width", "output_width" })
        {
            context.Request["configuration"]!["model_configuration"]![field] = 1;
        }

        context.Request["configuration"]!["model_configuration"]!["rms_epsilon"] = 3.0;
        List<TensorPackRecord> parameters = [];
        foreach (
            string name in new[]
            {
                "input_projection.weight",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "output_projection.weight",
            }
        )
        {
            parameters.Add(
                ForwardOperationTestContext.Floating(name, [1, 1], [name == "input_projection.weight" ? 1.0F : 2.0F])
            );
        }

        parameters.Add(ForwardOperationTestContext.Floating("blocks.00000000.normalization_scale", [1], [1.0F]));
        parameters.Add(ForwardOperationTestContext.Floating("final_normalization.normalization_scale", [1], [1.0F]));
        context.WritePack("parameters", parameters);
        context.WritePack("input", [ForwardOperationTestContext.Floating("input", [2, 1], [inputValue, inputValue])]);
        context.SaveRequest();

        // When: The shipped executable evaluates the explicit nonzero source tensors.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: GRAPH-001 gives up=gate=2*x/sqrt(x*x+3), r=x+2*up*gate*sigmoid(gate), output=2*r/sqrt(r*r+3).
        RequireSuccess(context, result, 1);
        double projection = 2.0 * inputValue / Math.Sqrt(inputValue * inputValue + 3.0);
        double residual = inputValue + 2.0 * projection * projection / (1.0 + Math.Exp(-projection));
        double expected = 2.0 * residual / Math.Sqrt(residual * residual + 3.0);
        TensorPackRecord output = context.ReadOutput("output");
        Assert.Equal(new ulong[] { 2, 1 }, output.Dimensions.ToArray());
        foreach (float value in ForwardOperationTestContext.Values(output))
        {
            // Tolerance: 1e-6 permits accumulated FP32 rounding, not a TOL-001 conformance verdict.
            double graphError = Math.Abs(value - expected);
            Assert.True(
                graphError <= 1.0E-6,
                $"Accumulated FP32 rounding must stay within 1e-6 of the closed form; error={graphError:R}."
            );
        }

        context.RequireUnchangedInputs();
    }

    private static void RequireSuccess(
        ForwardOperationTestContext context,
        RunnerProcessParityTests.ProcessResult result,
        int outputCount
    )
    {
        Assert.True(
            result.ExitCode == 0,
            File.Exists(context.ReportPath)
                ? File.ReadAllText(context.ReportPath)
                : $"Process exit {result.ExitCode} without a report: {result.StandardError}"
        );
        Assert.Empty(result.StandardOutput);
        Assert.Empty(result.StandardError);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        JsonElement root = report.RootElement;
        Assert.Equal("forward", root.GetProperty("verb").GetString());
        Assert.Equal("success", root.GetProperty("status").GetString());
        Assert.Equal(0, root.GetProperty("exit_code").GetInt32());
        Assert.Equal(outputCount, root.GetProperty("outputs").GetArrayLength());
        Assert.Equal(
            root.GetProperty("requested_execution").GetRawText(),
            root.GetProperty("resolved_execution").GetRawText()
        );
        JsonElement provenance = root.GetProperty("provenance");
        Assert.Equal(5, provenance.EnumerateObject().Count());
        Assert.Equal(0, provenance.GetProperty("snapshots").GetArrayLength());
        Assert.Equal(0, provenance.GetProperty("train_steps").GetArrayLength());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("selftest").ValueKind);
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("source_state_configuration_sha256").ValueKind);
    }
}
