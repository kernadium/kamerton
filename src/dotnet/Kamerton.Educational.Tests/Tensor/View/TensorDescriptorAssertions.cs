using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

internal static class TensorDescriptorAssertions
{
    internal static void Matches(TensorView expected, TensorViewDescriptor actual)
    {
        Assert.Equal(checked((byte)expected.Shape.Rank), actual.Rank);
        Assert.Equal(expected.Shape.Dimensions.ToArray(), actual.Shape.Dimensions.ToArray());
        Assert.Equal(expected.StridesElements.ToArray(), actual.StridesElements.ToArray());
        Assert.Equal(expected.StorageOffsetElements, actual.StorageOffsetElements);
        Assert.Equal(expected.StorageExtentElements, actual.StorageExtentElements);
        Assert.Equal(expected.StorageIdentity, actual.StorageIdentity);
        Assert.Equal(expected.AxisOrder.ToArray(), actual.AxisOrder.ToArray());
        Assert.Equal(
            expected.Transform.SourceAxisForLogicalAxis.ToArray(),
            actual.Transform.SourceAxisForLogicalAxis.ToArray()
        );
        Assert.Equal(expected.Transform.StepElements.ToArray(), actual.Transform.StepElements.ToArray());
        Assert.Equal(expected.ElementDType, actual.ElementDType);
    }
}
