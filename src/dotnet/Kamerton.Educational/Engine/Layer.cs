using System.Collections.Generic;
using System.Diagnostics;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Educational.Engine;

/// <summary>A named part of the model; concrete layers expose the steps they actually perform.</summary>
[DebuggerDisplay("{Name,nq}")]
internal abstract class Layer
{
    private protected Layer(string name, params ParameterName[] parameterNames)
    {
        Name = name;
        ParameterNames = System.Array.AsReadOnly(parameterNames);
    }

    internal string Name { get; }
    internal IReadOnlyList<ParameterName> ParameterNames { get; }
    internal ulong CompletedProjectionCount { get; private set; }

    private protected void RecordProjection()
    {
        CompletedProjectionCount = checked(CompletedProjectionCount + 1);
    }
}
