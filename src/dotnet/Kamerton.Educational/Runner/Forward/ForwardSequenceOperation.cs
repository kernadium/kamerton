using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Educational.Runner.Forward;

/// <summary>Ordinary output-only sequence over one public educational library owner.</summary>
internal static class ForwardSequenceOperation
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        AdmittedConfiguration configuration
    )
    {
        IReadOnlyList<ArtifactReference> sources = ForwardSequenceContract.OrderedInputs(request);
        int count = ForwardSequenceContract.ForwardCount(request, invocation.RequestPath, sources.Count);
        using PreparedForwardSession prepared = new(
            invocation,
            request,
            requestSha256,
            plan,
            execution,
            configuration,
            count
        );
        prepared.Run(count);
        prepared.Publish();
        return ProtocolConstants.SuccessExitCode;
    }
}
