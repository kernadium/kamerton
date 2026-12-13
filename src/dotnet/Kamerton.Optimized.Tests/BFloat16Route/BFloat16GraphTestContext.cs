using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.DataTypes;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Tests.Kernels;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Typed BF16 graph fixtures admitted through the ordinary configuration validator.</summary>
internal static class BFloat16GraphTestContext
{
    internal static ConfigurationRecord Configuration(
        LossIdentity loss = LossIdentity.MeanSquaredError,
        bool outputBias = true
    )
    {
        ConfigurationRecord source = OptimizedKernelTestContext.CreateConfiguration(
            loss,
            outputBias,
            batchSize: 2,
            rmsEpsilon: 0.25,
            blockCount: 2,
            intermediateWidth: 2
        );
        return ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                source.ModelConfiguration,
                source.WorkloadConfiguration,
                source.OptimizerConfiguration,
                ExecutionConfigurations.BFloat16Route
            )
        );
    }

    internal static TensorViewBinding View(float[] values, params ulong[] dimensions)
    {
        BFloat16[] stored = Array.ConvertAll(values, static value => DataTypeOperations.ConvertScalarToBFloat16(value));
        return TensorViewBinding.Create(FloatTensor<BFloat16>.Create(stored, new TensorShape(dimensions)));
    }

    internal static void AssertBits(uint[] expected, FloatTensor<BFloat16> actual)
    {
        Xunit.Assert.Equal(expected.Length, actual.Values.Length);
        for (int index = 0; index < expected.Length; index++)
        {
            Xunit.Assert.Equal(expected[index] >> 16, (uint)BitConverter.BFloat16ToUInt16Bits(actual.Values[index]));
        }
    }

    internal static void AssertBits(uint[] expected, FloatTensor actual)
    {
        Xunit.Assert.Equal(expected.Length, actual.Values.Length);
        for (int index = 0; index < expected.Length; index++)
        {
            Xunit.Assert.Equal(expected[index], BitConverter.SingleToUInt32Bits(actual.Values[index]));
        }
    }
}
