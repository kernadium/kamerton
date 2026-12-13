using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>The four declared roles of one block, resolved from the configuration-owned parameter plan.</summary>
internal sealed class BlockParameterNames
{
    internal BlockParameterNames(ParameterShapePlan plan, int blockNumber)
    {
        ShapePlan = plan;
        Name = ParameterShapePlan.BlockName(blockNumber);
        Normalization = Resolve(GraphParameterRole.BlockNormalizationScale);
        UpProjection = Resolve(GraphParameterRole.BlockUpProjectionWeight);
        GateProjection = Resolve(GraphParameterRole.BlockGateProjectionWeight);
        DownProjection = Resolve(GraphParameterRole.BlockDownProjectionWeight);

        ParameterName Resolve(GraphParameterRole role)
        {
            return plan[plan.BlockParameterIndex(blockNumber, role)].Name;
        }
    }

    internal string Name { get; }
    internal ParameterShapePlan ShapePlan { get; }
    internal ParameterName Normalization { get; }
    internal ParameterName UpProjection { get; }
    internal ParameterName GateProjection { get; }
    internal ParameterName DownProjection { get; }
}
