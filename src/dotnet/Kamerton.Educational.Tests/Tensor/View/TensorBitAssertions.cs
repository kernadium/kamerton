using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

internal static class TensorBitAssertions
{
    internal static void Equal(TensorView expected, TensorView actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        Assert.Equal(expected.ElementDType, actual.ElementDType);
        if (expected.ElementDType == ElementDType.BFloat16)
        {
            Assert.Equal(
                expected.GetReadOnlyStorage<BFloat16>().ToArray().Select(BitConverter.BFloat16ToUInt16Bits),
                actual.GetReadOnlyStorage<BFloat16>().ToArray().Select(BitConverter.BFloat16ToUInt16Bits)
            );
        }
        else
        {
            Assert.Equal(
                expected.GetReadOnlyStorage<float>().ToArray().Select(BitConverter.SingleToUInt32Bits),
                actual.GetReadOnlyStorage<float>().ToArray().Select(BitConverter.SingleToUInt32Bits)
            );
        }
    }
}
