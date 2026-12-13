using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Educational.Runner.Neurons;

/// <summary>Composes engine initialization behind the optimizer-owned reset-material port.</summary>
internal sealed class NeuronResetMaterialProvider : INeuronResetMaterialProvider
{
    private readonly NeuronResetMaterialAuthority authority;
    private readonly INormalMath normalMath;

    internal NeuronResetMaterialProvider(
        AdmittedConfiguration configuration,
        InitializationRecord initializationRecord,
        StrictNormalMathProviderAdmission normalMathProviderAdmission
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(normalMathProviderAdmission);
        authority = NeuronResetMaterialAuthority.Create(
            configuration.ModelConfiguration,
            configuration.OptimizerConfiguration,
            configuration.ConfigurationSha256,
            initializationRecord
        );
        normalMath = normalMathProviderAdmission.AdmitProvider();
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

        List<NeuronResetSliceMaterial> slices = [with(request.Selections.Count)];
        foreach (NeuronResetSelection selection in request.Selections)
        {
            NeuronResetWeightSlices weights = NeuronResetWeightMaterializer.Materialize(
                authority.ModelConfiguration,
                authority.ParameterSeed,
                new NeuronResetSliceAddress(
                    selection.BlockNumber,
                    selection.IntermediateIndex,
                    selection.ResetGeneration
                ),
                normalMath
            );
            (
                ParameterShapeDescriptor upProjection,
                ParameterShapeDescriptor gateProjection,
                ParameterShapeDescriptor downProjection
            ) = WeightDescriptors(selection.BlockNumber);
            slices.Add(
                new NeuronResetSliceMaterial(
                    selection,
                    NeuronResetMaterialAuthority.CreateTensor(
                        upProjection.Name.CanonicalName,
                        NeuronResetTensorAxis.Row,
                        selection.IntermediateIndex,
                        weights.UpProjectionRow
                    ),
                    NeuronResetMaterialAuthority.CreateTensor(
                        gateProjection.Name.CanonicalName,
                        NeuronResetTensorAxis.Row,
                        selection.IntermediateIndex,
                        weights.GateProjectionRow
                    ),
                    NeuronResetMaterialAuthority.CreateTensor(
                        downProjection.Name.CanonicalName,
                        NeuronResetTensorAxis.Column,
                        selection.IntermediateIndex,
                        weights.DownProjectionColumn
                    )
                )
            );
        }

        return new NeuronResetMaterialResult(
            request,
            NeuronResetMaterialContract.ProviderIdentity,
            request.ParameterSeedIdentity,
            NeuronResetMaterialContract.RouteIdentity,
            request.InitializationLineageIdentitySha256,
            slices
        );
    }

    private (
        ParameterShapeDescriptor Up,
        ParameterShapeDescriptor Gate,
        ParameterShapeDescriptor Down
    ) WeightDescriptors(int blockNumber)
    {
        int blockStart = checked(1 + (ParameterShapePlan.DescriptorsPerBlock * blockNumber));
        ParameterShapeDescriptor up = authority.ParameterPlan[blockStart + 1];
        ParameterShapeDescriptor gate = authority.ParameterPlan[blockStart + 2];
        ParameterShapeDescriptor down = authority.ParameterPlan[blockStart + 3];
        if (
            up.GraphRole != GraphParameterRole.BlockUpProjectionWeight
            || gate.GraphRole != GraphParameterRole.BlockGateProjectionWeight
            || down.GraphRole != GraphParameterRole.BlockDownProjectionWeight
        )
        {
            throw new OptimizerException("Reset provider parameter plan lacks its ordered weight triple.");
        }

        return (up, gate, down);
    }
}
