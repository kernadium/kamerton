using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>Consumer-owned provider port for all-or-nothing deterministic reset material.</summary>
internal interface INeuronResetMaterialProvider
{
    NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request);
}
