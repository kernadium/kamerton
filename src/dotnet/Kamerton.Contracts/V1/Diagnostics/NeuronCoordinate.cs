using System;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>A nonnegative GRAPH-001 intermediate-neuron coordinate; default(0,0) is valid.</summary>
/// <remarks>The consuming model still admits its range, parameter generation and operation authority.</remarks>
public readonly record struct NeuronCoordinate : IComparable<NeuronCoordinate>
{
    /// <summary>Names an unbound neuron without granting model or generation authority.</summary>
    /// <param name="blockNumber">The nonnegative residual-block ordinal.</param>
    /// <param name="intermediateIndex">The nonnegative intermediate-neuron ordinal.</param>
    public NeuronCoordinate(int blockNumber, int intermediateIndex)
    {
        if (blockNumber < 0 || intermediateIndex < 0)
        {
            throw new DiagnosticException("Diagnostic reset coordinates must be nonnegative integers.");
        }
        BlockNumber = blockNumber;
        IntermediateIndex = intermediateIndex;
    }

    /// <summary>The residual block ordinal.</summary>
    public int BlockNumber { get; }

    /// <summary>The intermediate-neuron ordinal within that block.</summary>
    public int IntermediateIndex { get; }

    /// <summary>Uses the protocol's numeric block-then-neuron ordering.</summary>
    /// <param name="other">The other nonnegative coordinate.</param>
    public int CompareTo(NeuronCoordinate other)
    {
        int blockOrder = BlockNumber.CompareTo(other.BlockNumber);
        return blockOrder != 0 ? blockOrder : IntermediateIndex.CompareTo(other.IntermediateIndex);
    }

    /// <summary>Names both components when a local algorithm deconstructs the coordinate.</summary>
    /// <param name="blockNumber">The residual-block ordinal.</param>
    /// <param name="intermediateIndex">The intermediate-neuron ordinal.</param>
    public void Deconstruct(out int blockNumber, out int intermediateIndex)
    {
        blockNumber = BlockNumber;
        intermediateIndex = IntermediateIndex;
    }

    /// <summary>Compares coordinates in numeric block-then-neuron order.</summary>
    public static bool operator <(NeuronCoordinate left, NeuronCoordinate right)
    {
        return left.CompareTo(right) < 0;
    }

    /// <summary>Compares coordinates in numeric block-then-neuron order.</summary>
    public static bool operator >(NeuronCoordinate left, NeuronCoordinate right)
    {
        return left.CompareTo(right) > 0;
    }

    /// <summary>Compares coordinates in numeric block-then-neuron order.</summary>
    public static bool operator <=(NeuronCoordinate left, NeuronCoordinate right)
    {
        return left.CompareTo(right) <= 0;
    }

    /// <summary>Compares coordinates in numeric block-then-neuron order.</summary>
    public static bool operator >=(NeuronCoordinate left, NeuronCoordinate right)
    {
        return left.CompareTo(right) >= 0;
    }
}
