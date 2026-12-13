using System;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;

namespace Kamerton.Educational.Engine;

/// <summary>Bounded descriptions of stored values: reads and exact BF16 widening, never model recomputation.</summary>
internal static class TensorText
{
    // Derived: eight leading values keep an expanded debugger row bounded; not a numerical parameter.
    private const int ShownValues = 8;

    internal static string Describe(string meaning, TensorView values)
    {
        StringBuilder text = new();
        text.Append(
            CultureInfo.InvariantCulture,
            $"{meaning} [{values.Shape[0]} x {values.Shape[1]}] {values.ElementDType}:"
        );
        for (int column = 0; column < (int)Math.Min(values.Shape[1], ShownValues); column++)
        {
            text.Append(' ').Append(Read(values, 0, column).ToString("G6", CultureInfo.InvariantCulture));
        }

        return text.ToString();
    }

    internal static float Read(TensorView values, int row, int column)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfNegative(column);
        ReadOnlySpan<ulong> indices = [(ulong)row, (ulong)column];
        int index = values.GetStorageIndex(indices);
        return values.ElementDType switch
        {
            ElementDType.Binary32 => values.GetReadOnlyStorage<float>()[index],
            ElementDType.BFloat16 => (float)values.GetReadOnlyStorage<BFloat16>()[index],
            _ => throw new DataTypeException("Neuron display requires an admitted compute storage dtype."),
        };
    }
}

[DebuggerDisplay("neuron {Neuron}: up {UpProjection}, gate {GateProjection}")]
internal readonly record struct NeuronSignalRow(int Neuron, float UpProjection, float GateProjection);

/// <summary>
/// Expands the first example's actual stored raw signals; it does not run a projection or activation.
/// </summary>
internal sealed class NeuronSignalsDebugView(NeuronSignals signals)
{
    [DebuggerBrowsable(DebuggerBrowsableState.RootHidden)]
    public NeuronSignalRow[] Neurons
    {
        get
        {
            NeuronSignalRow[] rows = new NeuronSignalRow[(int)signals.UpProjection.Shape[1]];
            for (int neuron = 0; neuron < rows.Length; neuron++)
            {
                rows[neuron] = new NeuronSignalRow(
                    neuron,
                    TensorText.Read(signals.UpProjection, 0, neuron),
                    TensorText.Read(signals.GateProjection, 0, neuron)
                );
            }

            return rows;
        }
    }
}
