using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>Engine-supplied cohort lookup and binary32 parameter reader for direct neuron-reset checks.</summary>
internal interface INeuronResetDirectMaterialHost
{
    ulong GetExpectedCohortOrdinal(int blockNumber, ulong intermediateIndex);

    ReadOnlySpan<float> ReadParameterValues(ParameterName parameter, string role);
}

/// <summary>
/// Checks the slices of a direct reset event against the produced parameters: each slice names a coordinate and cohort
/// inside the model, and its three digests are those of the up-projection row, the gate-projection row and the
/// down-projection column. Each engine supplies its host implementation and parameter plan.
/// </summary>
internal static class NeuronResetDirectMaterial
{
    internal static void Require(
        ModelConfiguration model,
        NeuronResetEvent reset,
        IReadOnlyList<IParameterShape> plan,
        INeuronResetDirectMaterialHost host
    )
    {
        ArgumentNullException.ThrowIfNull(host);
        foreach (NeuronResetEventSlice slice in reset.SelectedSlices)
        {
            if (
                slice.BlockNumber >= model.BlockCount
                || slice.IntermediateIndex >= model.IntermediateWidth
                || slice.UpdateCohortOrdinal
                    != host.GetExpectedCohortOrdinal(slice.BlockNumber, checked((ulong)slice.IntermediateIndex))
            )
            {
                throw new ArgumentException(
                    "Direct reset material has a coordinate/cohort outside the admitted model."
                );
            }

            (ParameterName upProjection, ParameterName gateProjection, ParameterName downProjection) =
                NeuronResetEventAssembly.ProjectionNames(plan, slice.BlockNumber);
            int offset = checked(slice.IntermediateIndex * model.ModelWidth);
            string upProjectionHash = NeuronResetSliceDigest.Hash(
                upProjection,
                host.ReadParameterValues(upProjection, "reset up projection").Slice(offset, model.ModelWidth)
            );
            string gateProjectionHash = NeuronResetSliceDigest.Hash(
                gateProjection,
                host.ReadParameterValues(gateProjection, "reset gate projection").Slice(offset, model.ModelWidth)
            );
            ReadOnlySpan<float> downProjectionValues = host.ReadParameterValues(
                downProjection,
                "reset down projection"
            );
            float[] column = new float[model.ModelWidth];
            for (int row = 0; row < column.Length; row++)
            {
                column[row] = downProjectionValues[checked((row * model.IntermediateWidth) + slice.IntermediateIndex)];
            }

            string downProjectionHash = NeuronResetSliceDigest.Hash(downProjection, column);
            if (
                upProjectionHash != slice.UpProjectionRowSha256
                || gateProjectionHash != slice.GateProjectionRowSha256
                || downProjectionHash != slice.DownProjectionColumnSha256
            )
            {
                throw new ArgumentException(
                    "Direct reset event material does not match its produced parameter slices."
                );
            }
        }
    }
}
