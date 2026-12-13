using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;

namespace Kamerton.Educational.Runner.Training;

internal readonly record struct TrainingBatch(
    WorkloadConfiguration Workload,
    TensorView Input,
    TensorView Target,
    string BatchIdentity
);

internal sealed record PreparedTrainingStep(
    EducationalExecutionStepResult Result,
    EducationalTrainingSnapshot Snapshot,
    ComputeParameterRegistry ComputeParameters
);

internal sealed partial class EducationalTrainingState
{
    /// <summary>
    /// Owner-private coordinator, created after its source snapshot; only the owner may adopt the prepared result.
    /// </summary>
    private sealed class Trainer(EducationalTrainingState owner)
    {
        internal PreparedTrainingStep Prepare(
            TrainingBatch batch,
            ComputeParameterRegistry parameters,
            ValidatedExecutionConfiguration execution,
            FreezeSelection freezeSelection
        )
        {
            EducationalTrainingSnapshot source = owner.currentSnapshot;
            ModelConfiguration model = owner.configuration.ModelConfiguration;
            parameters.RequireBinding(model, source.Parameters, execution);
            Loss.RequireTarget(model, batch.Workload, batch.Target);
            OptimizerPhaseIdentity phase = owner.CreatePhase(
                batch.Workload,
                OptimizerPhaseIdentity.CaptureSource("input", batch.Input),
                batch.Target
            );

            // 1. Predict through the model; retain this generation's stored intermediates.
            GraphForwardResult forward = GraphForward.Execute(
                model,
                batch.Workload,
                parameters,
                batch.Input,
                batch.BatchIdentity,
                execution
            );
            // 2. Measure loss and collect every stored gradient before any parameter update.
            GraphBackwardResult backward = GraphBackward.Execute(
                model,
                batch.Workload,
                source.Parameters,
                parameters,
                forward.ActivationCache,
                batch.Target,
                batch.BatchIdentity,
                execution
            );
            // 3. Prepare AdamW's complete next snapshot without changing the current generation.
            EducationalTrainingSnapshot next = owner.PrepareOptimizerSnapshot(
                source,
                backward.GradientRegistry,
                freezeSelection,
                phase.ConfigurationSha256,
                phase
            );
            // 4. Finish mirrors and the returned report before publication. BF16 round-in may still refuse.
            ComputeParameterRegistry nextCompute = ComputeParameterRegistry.Create(
                model,
                next.Parameters,
                execution,
                parameters.Model
            );
            EducationalExecutionStepResult result = new(
                forward.Output,
                backward,
                next,
                source.SourceConfigurationSha256
            );
            return new PreparedTrainingStep(result, next, nextCompute);
        }
    }
}
