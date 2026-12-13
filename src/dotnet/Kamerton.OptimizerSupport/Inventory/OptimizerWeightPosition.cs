using System.Diagnostics;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Inventory;

/// <summary>A debugger address in the immutable source generation, not permission to adopt a candidate.</summary>
/// <remarks>
/// The default contains no tensor/generation authority. Only the admitted loop binds a real position.
/// </remarks>
[DebuggerDisplay("{Tensor.CanonicalName,nq}, element {ElementNumber}, neuron {Neuron}, source {SourceGeneration}")]
internal readonly record struct OptimizerWeightPosition
{
    private readonly ParameterShapeDescriptor descriptor;

    private OptimizerWeightPosition(
        ParameterShapeDescriptor descriptor,
        OptimizerParameterGenerationId generation,
        ulong elementNumber
    )
    {
        this.descriptor = descriptor;
        SourceGeneration = generation;
        ElementNumber = elementNumber;
    }

    internal ParameterName Tensor => descriptor.Name;
    internal OptimizerParameterGenerationId SourceGeneration { get; }
    internal ulong ElementNumber { get; }
    internal ulong TensorRow => descriptor.Shape.Rank == 2 ? ElementNumber / descriptor.Shape[1] : ElementNumber;
    internal ulong TensorColumn => descriptor.Shape.Rank == 2 ? ElementNumber % descriptor.Shape[1] : 0;

    /// <summary>
    /// The admitted streaming loop supplies the valid element; no raw-input checks are repeated per weight.
    /// </summary>
    internal static OptimizerWeightPosition ForAdmittedElement(
        ParameterShapeDescriptor descriptor,
        OptimizerParameterGenerationId generation,
        ulong elementNumber
    )
    {
        return new OptimizerWeightPosition(descriptor, generation, elementNumber);
    }

    // Coordinate/raster interpretation happens only when inspected, not on the scalar update path.
    internal NeuronCoordinate? Neuron =>
        descriptor.GraphRole switch
        {
            GraphParameterRole.BlockUpProjectionWeight or GraphParameterRole.BlockGateProjectionWeight =>
                new NeuronCoordinate(
                    descriptor.BlockOrdinal!.Value,
                    checked((int)(ElementNumber / descriptor.Shape[1]))
                ),
            GraphParameterRole.BlockDownProjectionWeight => new NeuronCoordinate(
                descriptor.BlockOrdinal!.Value,
                checked((int)(ElementNumber % descriptor.Shape[1]))
            ),
            _ => null,
        };
}
