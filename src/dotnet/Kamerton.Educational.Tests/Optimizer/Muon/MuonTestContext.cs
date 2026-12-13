using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Executions;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

internal static class MuonTestContext
{
    internal static OptimizerConfiguration Configuration(
        OptimizerVariant variant,
        double momentum = 0.5,
        double rate = 0.01,
        double decay = 0.1
    ) => new(variant, rate, 0.9, 0.99, 1e-8, decay, new OptimizerVariantPayload(), momentum);

    internal static ParameterShapePlan Plan(int modelWidth = 3, int intermediateWidth = 2) =>
        ParameterShapePlan.Create(new ModelConfiguration(2, modelWidth, intermediateWidth, 1, 2, true, 1e-6));

    internal static GradientRegistry Gradients(ParameterRegistry parameters)
    {
        List<GradientRegistryCandidate> candidates = [];
        foreach (ParameterRegistryEntry parameter in parameters)
        {
            float[] values = new float[checked((int)parameter.Tensor.Shape.ElementCount)];
            for (int element = 0; element < values.Length; element++)
            {
                values[element] = 0.125F * ((element % 3) + 1);
            }
            candidates.Add(
                new GradientRegistryCandidate(
                    parameter.Name,
                    TensorView.AdmitContiguous(values, parameter.Tensor.Shape, ElementDType.Binary32)
                )
            );
        }
        return GradientRegistry.Create(parameters, candidates);
    }

    internal static (AdmittedConfiguration Configuration, EducationalTrainingState Owner) Training(
        OptimizerVariant variant
    )
    {
        ParameterShapePlan plan = Plan();
        OptimizerConfiguration optimizer = Configuration(variant);
        AdmittedConfiguration configuration = EducationalExecutionTestContext.Configuration(
            plan.ModelConfiguration,
            optimizer,
            false
        );
        EducationalTrainingSnapshot snapshot = EducationalExecutionTestContext
            .State(
                configuration,
                EducationalExecutionTestContext.Parameters(
                    EducationalExecutionTestContext
                        .InitializedTraining(
                            plan.ModelConfiguration,
                            EducationalExecutionTestContext.Execution(false),
                            optimizer
                        )
                        .Snapshot
                )
            )
            .Snapshot;
        return (configuration, new EducationalTrainingState(configuration, snapshot));
    }

    internal static NeuronResetMaterialProvider ResetProvider(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot snapshot
    ) =>
        new(
            configuration,
            snapshot.InitializationRecord,
            StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
        );

    internal static EducationalTrainingState WithCount(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot source,
        ulong count
    )
    {
        UpdateCohortAgeState ages = source.OptimizerState.CohortAges;
        OptimizerState changed = OptimizerState.CreateAuthenticated(
            source.OptimizerState.Payload,
            UpdateCohortAgeState.CreateAuthenticated(
                (ulong)ages.FirstBetaProduct.Length,
                ages.FirstBetaProduct,
                ages.SecondBetaProduct,
                count
            ),
            source.OptimizerState.ParameterGenerationId
        );
        return new EducationalTrainingState(
            configuration,
            source.Parameters,
            changed,
            source.GenerationLedger,
            source.InitializationRecord
        );
    }

    internal static FreezeSelection Active(ParameterShapePlan plan) =>
        FreezeSelection.Create(OptimizerCohortLayout.Create(plan), []);
}
