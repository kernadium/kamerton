using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

/// <summary>Immutable, containment-checked destinations for one protocol outcome.</summary>
internal sealed class ArtifactPublicationPlan
{
    internal ArtifactPublicationPlan(
        string outputDirectory,
        string reportDestination,
        IReadOnlyList<ArtifactPublicationTarget> expectedOutputs
    )
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(reportDestination);
        ArgumentNullException.ThrowIfNull(expectedOutputs);

        string canonicalOutputDirectory = Path.GetFullPath(outputDirectory);
        string canonicalReportDestination = Path.GetFullPath(reportDestination);
        ArtifactPath.ValidatePublicationDestination(canonicalReportDestination, canonicalOutputDirectory);
        ValidateTargets(expectedOutputs, canonicalOutputDirectory, canonicalReportDestination);

        OutputDirectory = canonicalOutputDirectory;
        ReportDestination = canonicalReportDestination;
        ExpectedOutputs = Capture(expectedOutputs);
    }

    internal string OutputDirectory { get; }

    internal string ReportDestination { get; }

    internal IReadOnlyList<ArtifactPublicationTarget> ExpectedOutputs { get; }

    private static void ValidateTargets(
        IReadOnlyList<ArtifactPublicationTarget> targets,
        string outputDirectory,
        string reportDestination
    )
    {
        StringComparer pathComparer = OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;
        HashSet<string> destinations = [with(pathComparer), reportDestination];
        HashSet<string> names = [with(StringComparer.Ordinal)];
        foreach (ArtifactPublicationTarget? target in targets)
        {
            ArgumentNullException.ThrowIfNull(target);
            ArgumentNullException.ThrowIfNull(target.Declaration);
            ArtifactPath.ValidateArtifactName(target.Declaration.Name, "output name");
            ArtifactPath.ValidatePublicationDestination(target.Destination, outputDirectory);
            if (!destinations.Add(Path.GetFullPath(target.Destination)) || !names.Add(target.Declaration.Name))
            {
                throw new ArgumentException("Report and ordered output identities must be unique.", nameof(targets));
            }
        }
    }

    private static ReadOnlyCollection<ArtifactPublicationTarget> Capture(
        IReadOnlyList<ArtifactPublicationTarget> targets
    )
    {
        ArtifactPublicationTarget[] captured = new ArtifactPublicationTarget[targets.Count];
        for (int targetIndex = 0; targetIndex < targets.Count; targetIndex++)
        {
            ArtifactPublicationTarget target = targets[targetIndex];
            captured[targetIndex] = new ArtifactPublicationTarget(
                target.Declaration,
                Path.GetFullPath(target.Destination)
            );
        }

        return Array.AsReadOnly(captured);
    }
}

/// <summary>One validated request declaration paired with its native destination.</summary>
internal sealed record ArtifactPublicationTarget(OutputDeclaration Declaration, string Destination);
