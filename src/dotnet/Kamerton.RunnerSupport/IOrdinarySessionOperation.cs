using System;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.Session;

namespace Kamerton.RunnerSupport;

/// <summary>
/// Engine-owned admitted lifetime; completion, numerical checks and final publication remain native responsibilities.
/// </summary>
internal interface IOrdinarySessionOperation : IDisposable
{
    int WorkLimit { get; }
    OrdinarySessionCompletionPolicy CompletionPolicy { get; }
    void Run(int workCount);
    ArtifactReference Finish();
}
