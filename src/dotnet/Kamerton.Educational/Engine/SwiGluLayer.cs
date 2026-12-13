using System;
using System.Collections.Immutable;
using System.Numerics;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Neurons;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.SwiGlu;

namespace Kamerton.Educational.Engine;

/// <summary>Runs real neuron computations while retaining the operator's example-then-neuron traversal.</summary>
/// <remarks>Private construction keeps the admitted routes closed. One generic implementation avoids
/// twin per-dtype drivers; C#15 closed types cannot name a generic direct descendant.</remarks>
internal abstract class SwiGluLayer : Layer
{
    private SwiGluLayer(ModelConfiguration configuration, int blockNumber, BlockParameterNames names)
        : base(names.Name + ".neurons", names.UpProjection, names.GateProjection)
    {
        BlockNumber = blockNumber;
        UpProjectionName = names.UpProjection;
        GateProjectionName = names.GateProjection;
        ImmutableArray<Neuron>.Builder neurons = ImmutableArray.CreateBuilder<Neuron>(configuration.IntermediateWidth);
        for (int index = 0; index < configuration.IntermediateWidth; index++)
        {
            neurons.Add(new Neuron(new NeuronCoordinate(blockNumber, index), names));
        }

        Neurons = neurons.MoveToImmutable();
    }

    internal int BlockNumber { get; }
    internal ParameterName UpProjectionName { get; }
    internal ParameterName GateProjectionName { get; }
    internal ImmutableArray<Neuron> Neurons { get; }

    internal static SwiGluLayer Create(
        ModelConfiguration configuration,
        int blockNumber,
        BlockParameterNames names,
        EducationalExecutionProfile profile
    )
    {
        // Choose storage once when constructing this stable layer, not again at each numerical stage.
        return profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => new Typed<float, Binary32KernelStorage>(
                configuration,
                blockNumber,
                names
            ),
            EducationalExecutionProfile.Bfloat16Conformance => new Typed<BFloat16, BFloat16KernelStorage>(
                configuration,
                blockNumber,
                names
            ),
            _ => throw new ArgumentOutOfRangeException(
                nameof(profile),
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    internal NeuronWeightsBinding Bind(ComputeParameterRegistry parameters, DownProjection downProjection)
    {
        return new NeuronWeightsBinding(
            parameters.ParameterGenerationId,
            parameters.GetTensor(UpProjectionName),
            parameters.GetTensor(GateProjectionName),
            parameters.GetTensor(downProjection.WeightName)
        );
    }

    internal abstract NeuronSignals Project(NormalizedStream input, NeuronWeightsBinding weights);

    private NeuronSignals ProjectTyped<StorageElement, StorageSemantics>(
        TensorView input,
        TensorView up,
        TensorView gate
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        MatrixProductInputs<StorageElement> upInputs = new(input, up);
        MatrixProductInputs<StorageElement> gateInputs = new(input, gate);
        FreshMatrixWriter<StorageElement, StorageSemantics> upProjection = Allocate<StorageElement, StorageSemantics>(
            input,
            "Matrix multiplication result"
        );
        for (ulong batchIndex = 0; batchIndex < input.Shape[0]; batchIndex++)
        {
            foreach (Neuron neuron in Neurons)
            {
                upProjection.Store(
                    batchIndex,
                    (ulong)neuron.IntermediateIndex,
                    neuron.WeightedSum<StorageElement, StorageSemantics>(upInputs, batchIndex)
                );
            }
        }

        // The whole up stage is stored before any gate-stage calculation, including first-refusal order.
        TensorView storedUpProjection = upProjection.Admit();
        RecordProjection();
        FreshMatrixWriter<StorageElement, StorageSemantics> gateProjection = Allocate<StorageElement, StorageSemantics>(
            input,
            "Matrix multiplication result"
        );
        for (ulong batchIndex = 0; batchIndex < input.Shape[0]; batchIndex++)
        {
            foreach (Neuron neuron in Neurons)
            {
                gateProjection.Store(
                    batchIndex,
                    (ulong)neuron.IntermediateIndex,
                    neuron.WeightedSum<StorageElement, StorageSemantics>(gateInputs, batchIndex)
                );
            }
        }

        TensorView storedGateProjection = gateProjection.Admit();
        RecordProjection();
        return new NeuronSignals(storedUpProjection, storedGateProjection);
    }

    internal abstract GatedActivation Activate(NeuronSignals signals);

    private GatedActivation ActivateTyped<StorageElement, StorageSemantics>(NeuronSignals signals)
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        SwiGluInputs<StorageElement> inputs = new(signals.UpProjection, signals.GateProjection);
        FreshMatrixWriter<StorageElement, StorageSemantics> output = Allocate<StorageElement, StorageSemantics>(
            signals.UpProjection,
            "SwiGLU result"
        );
        for (ulong batchIndex = 0; batchIndex < signals.UpProjection.Shape[0]; batchIndex++)
        {
            foreach (Neuron neuron in Neurons)
            {
                output.Store(
                    batchIndex,
                    (ulong)neuron.IntermediateIndex,
                    neuron.Activate<StorageElement, StorageSemantics>(inputs, batchIndex)
                );
            }
        }

        return new GatedActivation(output.Admit());
    }

    internal abstract NeuronSignalGradients Gradients(NeuronSignals signals, GatedActivationGradient arriving);

    private NeuronSignalGradients GradientsTyped<StorageElement, StorageSemantics>(
        NeuronSignals signals,
        TensorView arriving
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        SwiGluBackwardInputs<StorageElement> inputs = new(signals.UpProjection, signals.GateProjection, arriving);
        FreshMatrixWriter<StorageElement, StorageSemantics> upGradient = Allocate<StorageElement, StorageSemantics>(
            signals.UpProjection,
            "SwiGLU-backward up-projection gradient"
        );
        FreshMatrixWriter<StorageElement, StorageSemantics> gateGradient = Allocate<StorageElement, StorageSemantics>(
            signals.UpProjection,
            "SwiGLU-backward gate gradient"
        );
        for (ulong batchIndex = 0; batchIndex < signals.UpProjection.Shape[0]; batchIndex++)
        {
            foreach (Neuron neuron in Neurons)
            {
                neuron.SplitGradient<StorageElement, StorageSemantics>(inputs, batchIndex, upGradient, gateGradient);
            }
        }

        return new NeuronSignalGradients(upGradient.Admit(), gateGradient.Admit());
    }

    private FreshMatrixWriter<StorageElement, StorageSemantics> Allocate<StorageElement, StorageSemantics>(
        TensorView batchShaped,
        string role
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        return FreshMatrixWriter<StorageElement, StorageSemantics>.Allocate(
            batchShaped.Shape[0],
            (ulong)Neurons.Length,
            role
        );
    }

    private sealed class Typed<StorageElement, StorageSemantics>(
        ModelConfiguration configuration,
        int blockNumber,
        BlockParameterNames names
    ) : SwiGluLayer(configuration, blockNumber, names)
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        internal override NeuronSignals Project(NormalizedStream input, NeuronWeightsBinding weights)
        {
            return ProjectTyped<StorageElement, StorageSemantics>(
                input.Values,
                weights.Up.TransposeRankTwo(),
                weights.Gate.TransposeRankTwo()
            );
        }

        internal override GatedActivation Activate(NeuronSignals signals)
        {
            return ActivateTyped<StorageElement, StorageSemantics>(signals);
        }

        internal override NeuronSignalGradients Gradients(NeuronSignals signals, GatedActivationGradient arriving)
        {
            return GradientsTyped<StorageElement, StorageSemantics>(signals, arriving.Values);
        }
    }
}
