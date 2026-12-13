using System;
using System.Buffers.Binary;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>
/// Verifies kernel finite-guard refusal, little-endian parameter fingerprinting, span-accelerated q8
/// block validation, and parallel bfloat16 compute-parameter preparation.
/// </summary>
public sealed class OptimizedSimdValidationTests
{
    /// <summary>Verifies KernelGuard enforces nonfinite refusal for both binary32 and bfloat16 spans.</summary>
    [Fact]
    public void ShouldRefuseNonFiniteValuesWhenKernelGuardValidatesSpans()
    {
        // Given: Finite and nonfinite binary32 and bfloat16 spans.
        float[] finiteFloat = CreateFiniteBinary32Values(17);
        float[] badFloat = [.. finiteFloat];
        badFloat[^1] = float.NaN;
        BFloat16[] finiteBFloat16 =
        [
            BitConverter.UInt16BitsToBFloat16(0x0000),
            BitConverter.UInt16BitsToBFloat16(0x7F7F),
        ];
        BFloat16[] badBFloat16 = [BitConverter.UInt16BitsToBFloat16(0x0000), BitConverter.UInt16BitsToBFloat16(0x7FC0)];

        // When: KernelGuard validates each span.
        KernelGuard.RequireFinite(finiteFloat, "Test binary32 span");
        KernelGuard.RequireFinite<BFloat16>(finiteBFloat16, "Test bfloat16 span");
        KernelException floatError = Assert.Throws<KernelException>(() =>
            KernelGuard.RequireFinite(badFloat, "Test binary32 span")
        );
        KernelException bfloat16Error = Assert.Throws<KernelException>(() =>
            KernelGuard.RequireFinite<BFloat16>(badBFloat16, "Test bfloat16 span")
        );

        // Then: Finite spans pass and nonfinite spans throw NonFinite with their dtype spelling.
        Assert.Equal(KernelException.NonFinite, floatError.Code);
        Assert.Contains("fp32", floatError.Message, StringComparison.Ordinal);
        Assert.Equal(KernelException.NonFinite, bfloat16Error.Code);
        Assert.Contains("bf16", bfloat16Error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies zero-copy parameter fingerprinting matches explicit little-endian SHA-256 bytes.</summary>
    [Fact]
    public void ShouldMatchExplicitLittleEndianSha256WhenFingerprintingLargeTensor()
    {
        // Given: A multi-batch binary32 tensor containing signed zero, subnormals, and negative values.
        const int ElementCount = 2500;
        TensorShape shape = new([25UL, 100UL]);
        float[] values = CreateFiniteBinary32Values(ElementCount);

        // When: ParameterGenerationFingerprint hashes the entry alongside an explicit little-endian reference.
        using ParameterGenerationFingerprint fingerprint = new();
        fingerprint.Append("input_projection.weight", shape, values);
        ParameterGenerationId observed = fingerprint.Complete(expectedEntryCount: 1);
        string expected = ComputeExplicitLittleEndianFingerprint("input_projection.weight", "25,100", values);

        // Then: The SHA-256 digest matches bit-for-bit.
        Assert.Equal(expected, observed.Value);
    }

    /// <summary>Verifies span-accelerated q8 block admission refuses missing endpoints and bad zero codes.</summary>
    [Fact]
    public void ShouldRefuseInvalidQ8BlockEndpointsAndZeroCodesWhenAdmissionRuns()
    {
        // Given: A zero-scale block with one wrong code and nonzero-scale blocks missing endpoints.
        byte[] badZeroCodes = new byte[256];
        Array.Fill(badZeroCodes, OptimizerQ8Codebooks.SignedZeroCode);
        badZeroCodes[200] = 128;

        byte[] missingSignedEndpoint = new byte[256];
        Array.Fill(missingSignedEndpoint, (byte)127);

        byte[] signedCodeZeroOnly = new byte[256];
        Array.Fill(signedCodeZeroOnly, (byte)127);
        signedCodeZeroOnly[17] = 0;

        byte[] unsignedWithCodeZeroOnly = new byte[256];
        Array.Fill(unsignedWithCodeZeroOnly, (byte)0);

        // When: Block admission checks each block.
        OptimizerException badZeroError = Assert.Throws<OptimizerException>(() =>
            BlockwiseQ8MomentStorage.RequireBlocks(OptimizerMomentKind.First, badZeroCodes, [0.0F])
        );
        OptimizerException signedMissingError = Assert.Throws<OptimizerException>(() =>
            BlockwiseQ8MomentStorage.RequireBlocks(OptimizerMomentKind.First, missingSignedEndpoint, [1.0F])
        );
        OptimizerException unsignedMissingError = Assert.Throws<OptimizerException>(() =>
            BlockwiseQ8MomentStorage.RequireBlocks(OptimizerMomentKind.Second, unsignedWithCodeZeroOnly, [1.0F])
        );
        BlockwiseQ8MomentStorage.RequireBlocks(OptimizerMomentKind.First, signedCodeZeroOnly, [1.0F]);

        // Then: Invalid blocks throw exact OPT-STATE-001 messages while signed code-0 endpoint passes.
        Assert.Contains("canonical zero code", badZeroError.Message, StringComparison.Ordinal);
        Assert.Contains("required endpoint code", signedMissingError.Message, StringComparison.Ordinal);
        Assert.Contains("required endpoint code", unsignedMissingError.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies parallel bfloat16 graph-engine construction matches sequential mirror preparation.</summary>
    [Fact]
    public void ShouldMatchSequentialMirrorPreparationWhenGraphEngineConstructsBFloat16Parameters()
    {
        // Given: A valid two-block configuration and populated primary parameter registry.
        ModelConfiguration model = new(
            inputWidth: 8,
            modelWidth: 8,
            intermediateWidth: 16,
            blockCount: 2,
            outputWidth: 4,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
        WorkloadConfiguration workload = new(batchSize: 2, LossIdentity.MeanSquaredError);
        ConfigurationRecord configuration = ConfigurationRecord.Create(
            model,
            workload,
            optimizerConfiguration: null,
            ExecutionConfigurations.BFloat16Route
        );
        OptimizedParameterRegistry parameters = CreateRegistry(configuration);

        // When: One engine prepares bfloat16 compute mirrors in parallel and one uses sequential preparation.
        OptimizedGraphEngine<BFloat16> parallelEngine = new(configuration, parameters);
        OptimizedGraphEngine<BFloat16> sequentialEngine = new(
            configuration,
            parameters,
            preparePrimary: OptimizedKernelSet<BFloat16>.PreparePrimaryParameter
        );
        BFloat16[] inputData = new BFloat16[16];
        for (int index = 0; index < inputData.Length; index++)
        {
            inputData[index] = BFloat16.CreateChecked((index - 7) * 0.125F);
        }

        TensorViewBinding input = TensorViewBinding.Create(
            new FloatTensor<BFloat16>(inputData, new TensorShape([2UL, 8UL]))
        );
        OptimizedGraphForwardResult<BFloat16> parallelForward = parallelEngine.Forward(workload, input, "cmp");
        OptimizedGraphForwardResult<BFloat16> sequentialForward = sequentialEngine.Forward(workload, input, "cmp");

        // Then: Both engines produce bit-for-bit identical forward outputs.
        Assert.Equal(
            Array.ConvertAll(sequentialForward.Output.Values.ToArray(), BitConverter.BFloat16ToUInt16Bits),
            Array.ConvertAll(parallelForward.Output.Values.ToArray(), BitConverter.BFloat16ToUInt16Bits)
        );
    }

    private static float[] CreateFiniteBinary32Values(int length)
    {
        float[] values = new float[length];
        for (int index = 0; index < length; index++)
        {
            values[index] = (index % 5) switch
            {
                0 => -0.0F,
                1 => float.Epsilon,
                2 => -float.Epsilon,
                3 => float.MaxValue,
                _ => (((index * 23) % 79) - 39) / 16.0F,
            };
        }

        return values;
    }

    private static string ComputeExplicitLittleEndianFingerprint(
        string canonicalName,
        string dimensions,
        ReadOnlySpan<float> values
    )
    {
        using IncrementalHash sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        sha.AppendData(Encoding.UTF8.GetBytes(canonicalName));
        sha.AppendData([(byte)0]);
        sha.AppendData(Encoding.ASCII.GetBytes(dimensions));
        sha.AppendData([(byte)0]);
        byte[] word = new byte[sizeof(float)];
        foreach (float value in values)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(word, BitConverter.SingleToUInt32Bits(value));
            sha.AppendData(word);
        }

        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }

    private static OptimizedParameterRegistry CreateRegistry(ConfigurationRecord configuration)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizedParameterCandidate[] candidates = new OptimizedParameterCandidate[plan.Count];
        for (int index = 0; index < plan.Count; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            float[] data = new float[checked((int)descriptor.Shape.ElementCount)];
            for (int element = 0; element < data.Length; element++)
            {
                data[element] = ((((element * 13) + (index * 5)) % 41) - 20) / 32.0F;
            }

            candidates[index] = new OptimizedParameterCandidate(
                descriptor.Name,
                TensorViewBinding.Create(new FloatTensor<float>(data, descriptor.Shape))
            );
        }

        return OptimizedParameterRegistry.Create(configuration, candidates);
    }
}
