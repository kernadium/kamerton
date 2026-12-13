using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.RandomNumberGeneration;
using MaterialRequestAuthentication = Kamerton.OptimizerSupport.Reset.NeuronResetMaterialRequestAuthentication<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.Cohort.OptimizerCohortLayout,
    Kamerton.OptimizerSupport.Resets.ResetMaterialRules<Kamerton.Optimized.Optimizer.Cohort.OptimizerCohortLayout>
>;

namespace Kamerton.Optimized.Runner;

/// <summary>Connects dotnet_optimized's PRNG materializer to the optimizer-owned reset port.</summary>
internal sealed class NeuronResetMaterialProvider : INeuronResetMaterialProvider
{
    private readonly NeuronResetMaterialAuthority authority;
    private readonly INormalMath normalMath;

    internal NeuronResetMaterialProvider(
        ConfigurationRecord configuration,
        InitializationRecord initializationRecord,
        StrictNormalMathProviderAdmission mathAdmission
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(mathAdmission);
        string configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        authority = NeuronResetMaterialAuthority.Create(
            configuration.ModelConfiguration,
            configuration.OptimizerConfiguration,
            configurationSha256,
            initializationRecord
        );
        normalMath = mathAdmission.AdmitProvider();
    }

    public NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        MaterialRequestAuthentication.Authenticate(
            authority.ParameterPlan,
            request.CurrentParameterGenerationId,
            request
        );
        authority.RequireBoundRequest(request);

        NeuronResetSliceMaterial[] slices = new NeuronResetSliceMaterial[request.Selections.Count];
        for (int index = 0; index < slices.Length; index++)
        {
            NeuronResetSelection selection = request.Selections[index];
            // ParameterShapePlan: input projection first, then normalization scale and three projections per block.
            int upProjectionIndex = checked(2 + (ParameterShapePlan.DescriptorsPerBlock * selection.BlockNumber));
            slices[index] = new NeuronResetSliceMaterial(
                selection,
                Materialize(authority.ParameterPlan[upProjectionIndex], selection, NeuronResetTensorAxis.Row),
                Materialize(authority.ParameterPlan[upProjectionIndex + 1], selection, NeuronResetTensorAxis.Row),
                Materialize(authority.ParameterPlan[upProjectionIndex + 2], selection, NeuronResetTensorAxis.Column)
            );
        }

        return new NeuronResetMaterialResult(
            request,
            NeuronResetMaterialContract.ProviderIdentity,
            authority.SeedIdentity,
            NeuronResetMaterialContract.RouteIdentity,
            request.InitializationLineageIdentitySha256,
            slices
        );
    }

    private NeuronResetTensorMaterial Materialize(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelection selection,
        NeuronResetTensorAxis axis
    )
    {
        float[] values = NeuronResetWeightMaterializer.MaterializeSlice(
            authority.ModelConfiguration,
            authority.ParameterSeed,
            descriptor,
            selection.IntermediateIndex,
            selection.ResetGeneration,
            normalMath
        );
        return NeuronResetMaterialAuthority.CreateTensor(
            descriptor.Name.CanonicalName,
            axis,
            selection.IntermediateIndex,
            values
        );
    }
}
