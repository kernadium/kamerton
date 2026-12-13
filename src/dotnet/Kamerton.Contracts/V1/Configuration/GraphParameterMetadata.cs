using Kamerton.Contracts.Semantics;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>The closed configuration roles, independent of any optimizer traversal.</summary>
internal enum GraphParameterRole
{
    InputProjectionWeight,
    BlockNormalizationScale,
    BlockUpProjectionWeight,
    BlockGateProjectionWeight,
    BlockDownProjectionWeight,
    FinalNormalizationScale,
    OutputProjectionWeight,
    OutputProjectionBias,
}

/// <summary>Borrowed name and shape metadata shared across contracts, diagnostics and optimizer support.</summary>
internal interface IParameterShape
{
    ParameterName Name { get; }
    TensorShape Shape { get; }
}

/// <summary>Borrowed model-configuration parameter plan metadata shared across family libraries.</summary>
internal interface IParameterPlan
{
    ModelConfiguration ModelConfiguration { get; }
}

/// <summary>Borrowed typed graph metadata; engines retain their descriptor implementation.</summary>
internal interface IGraphParameterMetadata : IParameterShape
{
    GraphParameterRole GraphRole { get; }
    int? BlockOrdinal { get; }
}
