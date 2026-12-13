using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Muon;

namespace Kamerton.Educational.Optimizer;

/// <summary>Closed educational algorithm dispatch; optimizer mathematics stay in their owning leaves.</summary>
internal sealed class EducationalOptimizer
{
    private readonly AdamWOptimizer? adamw;
    private readonly MuonOptimizer? muon;

    internal EducationalOptimizer(OptimizerConfiguration configuration, ParameterShapePlan plan)
    {
        if (OptimizerVariantContract.IsMuon(configuration.OptimizerVariant))
        {
            muon = new MuonOptimizer(configuration, plan);
            ParameterPlan = muon.ParameterPlan;
        }
        else
        {
            adamw = new AdamWOptimizer(configuration, plan);
            ParameterPlan = adamw.ParameterPlan;
        }
    }

    internal ParameterShapePlan ParameterPlan { get; }

    internal OptimizerStepCandidate Step(
        OptimizerStepRequest request,
        IOptimizerParameterUpdateTransaction transaction
    ) => muon is not null ? muon.Step(request, transaction) : adamw!.Step(request, transaction);
}
