using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;

namespace Kamerton.Optimized.Runner.Diagnostic;

/// <summary>
/// Detached native evidence only; missing reverse intermediates and per-sample losses are never recomputed.
/// </summary>
internal sealed class OptimizedDiagnosticRuntimeSnapshot
{
    private OptimizedDiagnosticRuntimeSnapshot(
        string batchIdentity,
        DiagnosticNumericSeries?[] gradients,
        Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neurons,
        Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layers
    )
    {
        BatchIdentity = batchIdentity;
        ParameterGradients = Array.AsReadOnly(gradients);
        Neurons = new ReadOnlyDictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix>(neurons);
        Layers = new ReadOnlyDictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix>(layers);
    }

    internal string BatchIdentity { get; }
    internal ReadOnlyCollection<DiagnosticNumericSeries?> ParameterGradients { get; }
    internal ReadOnlyDictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> Neurons { get; }
    internal ReadOnlyDictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> Layers { get; }

    internal static OptimizedDiagnosticRuntimeSnapshot Capture<TStorage>(
        OptimizedActivationCache<TStorage> cache,
        OptimizedGradientRegistry? gradients,
        OptimizedParameterRegistry parameters,
        ModelConfiguration model,
        WorkloadConfiguration workload
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (cache.Blocks.Count != model.BlockCount)
        {
            throw new DiagnosticException("Native diagnostic cache must cover the complete graph block inventory.");
        }
        Dictionary<(int Block, DiagnosticNeuronSignal Signal), DiagnosticNumericMatrix> neurons = [];
        Dictionary<(int Layer, DiagnosticLayerSignal Signal), DiagnosticNumericMatrix> layers = [];
        for (int index = 0; index < cache.Blocks.Count; index++)
        {
            OptimizedBlockActivation<TStorage> block = cache.Blocks[index];
            if (block.BlockNumber != index)
            {
                throw new DiagnosticException("Native diagnostic block ordinals must retain actual canonical order.");
            }
            neurons.Add(
                (index, DiagnosticNeuronSignal.Activation),
                Matrix(block.GatedActivation, workload.BatchSize, model.IntermediateWidth)
            );
            neurons.Add(
                (index, DiagnosticNeuronSignal.GatePreactivation),
                Matrix(block.SwiGlu.GateProjection, workload.BatchSize, model.IntermediateWidth)
            );
            FloatTensor<TStorage> residual =
                index + 1 < cache.Blocks.Count
                    ? cache.Blocks[index + 1].Normalization.ResidualStream
                    : cache.FinalActivation.Normalization.ResidualStream;
            layers.Add(
                (index, DiagnosticLayerSignal.Activation),
                Matrix(residual, workload.BatchSize, model.ModelWidth)
            );
        }
        layers.Add(
            (cache.Blocks.Count, DiagnosticLayerSignal.Activation),
            Matrix(cache.FinalActivation.Normalized, workload.BatchSize, model.ModelWidth)
        );
        return new OptimizedDiagnosticRuntimeSnapshot(
            cache.Scope.BatchIdentity.Value,
            CaptureGradients(gradients, parameters),
            neurons,
            layers
        );
    }

    private static DiagnosticNumericMatrix Matrix<TStorage>(FloatTensor<TStorage> tensor, int rows, int columns)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return tensor.Shape.Rank == 2 && tensor.Shape[0] == (ulong)rows && tensor.Shape[1] == (ulong)columns
            ? DiagnosticNumericEvidence.Matrix(rows, columns, tensor.Values)
            : throw new DiagnosticException("Native diagnostic signal must retain its exact batch and logical width.");
    }

    private static DiagnosticNumericSeries?[] CaptureGradients(
        OptimizedGradientRegistry? gradients,
        OptimizedParameterRegistry parameters
    )
    {
        DiagnosticNumericSeries?[] values = new DiagnosticNumericSeries?[parameters.Count];
        if (gradients is null)
        {
            return values;
        }
        if (!ReferenceEquals(gradients.SourceParameters, parameters) || gradients.Count != parameters.Count)
        {
            throw new DiagnosticException("Native diagnostic gradients must cover this exact primary owner.");
        }
        for (int index = 0; index < values.Length; index++)
        {
            if (
                gradients[index].Name != parameters[index].Name
                || gradients[index].Tensor.Shape != parameters[index].Tensor.Descriptor.Shape
            )
            {
                throw new DiagnosticException(
                    "Native diagnostic gradient names, order and shapes must join the primary inventory."
                );
            }
            values[index] = DiagnosticNumericEvidence.Series(gradients[index].Tensor.Values);
        }
        return values;
    }
}
