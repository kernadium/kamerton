using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Tests;

/// <summary>
/// Exact compute-lane views for prediction protocol assertions, not an independent numerical reference.
/// </summary>
internal static class PredictionTensorValues
{
    internal static float[] ReadLanes(TensorView tensor)
    {
        return tensor.ElementDType == ElementDType.Binary32
            ? tensor.GetReadOnlyStorage<float>().ToArray()
            : [.. tensor.GetReadOnlyStorage<BFloat16>().ToArray().Select(static value => (float)value)];
    }
}
