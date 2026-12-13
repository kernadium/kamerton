using System;
using System.IO;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Publication;

/// <summary>Staged report-last artifact publication boundary implemented by engine transactions.</summary>
internal interface IArtifactPublicationTransaction : IDisposable
{
    ArtifactPublicationPlan PublicationPlan { get; }

    ArtifactReference StageOutput(string outputName, Stream source, ulong byteCount);

    void Commit(EngineReport report);

    void Abort();
}
