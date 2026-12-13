using System.Globalization;
using System.IO;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

internal static partial class ArtifactPath
{
    /// <summary>Names exact final report bytes only after the ordinary report-last transaction has committed.</summary>
    internal static ArtifactReference PublishedSessionReport(string requestPath, ArtifactPublicationPlan plan)
    {
        ValidatePublicationDestination(plan.ReportDestination, plan.OutputDirectory);
        RejectSymbolicLinks(plan.ReportDestination);
        using FileStream source = File.OpenRead(plan.ReportDestination);
        long length = source.Length;
        if (length is <= 0 or > RunnerRequestMechanics.MaximumRequestByteCount)
        {
            throw new InvalidDataException("Ordinary final report exceeds its metadata budget.");
        }
        string digest = HashExactBytes(source, checked((ulong)length), "report");
        string directory = Path.GetDirectoryName(Path.GetFullPath(requestPath))!;
        return new ArtifactReference(
            "report",
            ProtocolConstants.ContractId,
            "application/json",
            Path.GetRelativePath(directory, plan.ReportDestination).Replace(Path.DirectorySeparatorChar, '/'),
            length.ToString(CultureInfo.InvariantCulture),
            digest
        );
    }
}
