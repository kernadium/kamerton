using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.IO;
using System.Runtime.ExceptionServices;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.Publication;

namespace Kamerton.RunnerSupport;

/// <summary>
/// Stages and verifies one declared artifact set before create-once publication.
/// The report is published last as commit evidence; separate publishes are not crash-atomic.
/// If a later publish fails, transaction-owned earlier publications are removed best-effort.
/// Portable filesystem implementations cannot promise directory-entry durability across power loss.
/// </summary>
internal class ArtifactPublicationMechanism : IArtifactPublicationTransaction
{
    private readonly ArtifactPublicationRecovery recovery;
    private readonly Func<EngineReport, bool> isSuccess;
    private readonly IStagedArtifactStore store;
    private readonly List<StagedOutput> stagedOutputs = [];
    private StagedArtifact? stagedReport;
    private TransactionState state;

    internal ArtifactPublicationMechanism(
        ArtifactPublicationPlan plan,
        IStagedArtifactStore store,
        Func<EngineReport, bool> isSuccess
    )
    {
        PublicationPlan = plan ?? throw new ArgumentNullException(nameof(plan));
        this.store = store ?? throw new ArgumentNullException(nameof(store));
        this.isSuccess = isSuccess ?? throw new ArgumentNullException(nameof(isSuccess));
        recovery = new ArtifactPublicationRecovery(store);
    }

    public ArtifactPublicationPlan PublicationPlan { get; }

    public ArtifactReference StageOutput(string outputName, Stream source, ulong byteCount)
    {
        EnsureOpen();
        ArgumentNullException.ThrowIfNull(source);
        try
        {
            if (stagedOutputs.Count >= PublicationPlan.ExpectedOutputs.Count)
            {
                throw OutputSetMismatch("The operation produced an undeclared extra output.");
            }

            ArtifactPublicationTarget target = PublicationPlan.ExpectedOutputs[stagedOutputs.Count];
            if (!string.Equals(outputName, target.Declaration.Name, StringComparison.Ordinal))
            {
                throw OutputSetMismatch("Produced outputs do not match the declared request order.");
            }

            ArtifactPath.ValidatePublicationDestination(target.Destination, PublicationPlan.OutputDirectory);
            StagedArtifact staged = store.Stage(target.Destination, source, byteCount, outputName);
            recovery.RegisterOutput(staged);
            ArtifactReference reference = new(
                target.Declaration.Name,
                target.Declaration.ContractId,
                target.Declaration.MediaType,
                target.Declaration.Path,
                byteCount.ToString(CultureInfo.InvariantCulture),
                staged.Sha256
            );
            stagedOutputs.Add(new StagedOutput(reference, staged));
            return reference;
        }
        catch (Exception error)
        {
            AbortAndThrow(error);
            throw new InvalidOperationException("Unreachable artifact-transaction path.");
        }
    }

    public void Commit(EngineReport report)
    {
        EnsureOpen();
        ArgumentNullException.ThrowIfNull(report);
        try
        {
            bool publishOutputs = ValidateReportOutputs(report);
            byte[] reportBytes = ProtocolJson.SerializeReport(report);
            using MemoryStream reportSource = new(reportBytes, writable: false);
            ArtifactPath.ValidatePublicationDestination(
                PublicationPlan.ReportDestination,
                PublicationPlan.OutputDirectory
            );
            StagedArtifact reportArtifact = store.Stage(
                PublicationPlan.ReportDestination,
                reportSource,
                checked((ulong)reportBytes.LongLength),
                "report"
            );
            recovery.RegisterReport(reportArtifact);
            stagedReport = reportArtifact;
            PreflightDestinations(publishOutputs);
            PublishInContractOrder(publishOutputs);
            state = TransactionState.Committed;
        }
        catch (Exception error)
        {
            AbortAndThrow(error);
        }
    }

    public void Abort()
    {
        EnsureOpen();
        state = TransactionState.Aborted;
        ArtifactCleanupResult cleanup = recovery.Cleanup();
        if (cleanup.Errors.Count != 0)
        {
            throw ArtifactPublicationRecovery.CreateCleanupException(
                "Artifact transaction cleanup failed.",
                cleanup,
                originalError: null
            );
        }
    }

    public void Dispose()
    {
        if (state == TransactionState.Open)
        {
            Abort();
        }
    }

    private bool ValidateReportOutputs(EngineReport report)
    {
        bool success = isSuccess(report);
        if (!success && (stagedOutputs.Count != 0 || report.Outputs.Count != 0))
        {
            throw OutputSetMismatch("A non-success report cannot publish result artifacts.");
        }

        if (!success)
        {
            return false;
        }

        if (stagedOutputs.Count != PublicationPlan.ExpectedOutputs.Count || report.Outputs.Count != stagedOutputs.Count)
        {
            throw OutputSetMismatch("The produced output set is incomplete.");
        }

        for (int outputIndex = 0; outputIndex < stagedOutputs.Count; outputIndex++)
        {
            if (!Equals(stagedOutputs[outputIndex].Reference, report.Outputs[outputIndex]))
            {
                throw OutputSetMismatch("Report output evidence does not match the staged artifact set.");
            }
        }

        return true;
    }

    private void PreflightDestinations(bool publishOutputs)
    {
        if (publishOutputs)
        {
            foreach (StagedOutput output in stagedOutputs)
            {
                ArtifactPath.ValidatePublicationDestination(
                    output.Artifact.Destination,
                    PublicationPlan.OutputDirectory
                );
                store.Preflight(output.Artifact);
            }
        }

        StagedArtifact report = stagedReport
            ?? throw new InvalidOperationException("The canonical report was not staged.");
        ArtifactPath.ValidatePublicationDestination(report.Destination, PublicationPlan.OutputDirectory);
        store.Preflight(report);
    }

    private void PublishInContractOrder(bool publishOutputs)
    {
        try
        {
            if (publishOutputs)
            {
                foreach (StagedOutput output in stagedOutputs)
                {
                    Publish(output.Artifact);
                }
            }

            Publish(stagedReport ?? throw new InvalidOperationException("The canonical report was not staged."));
        }
        catch (ArtifactWriteException)
        {
            throw;
        }
        catch (IOException error)
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputCommitFailed,
                "Artifact-set create-once publication failed; an absent report means uncommitted.",
                error
            );
        }
    }

    private void Publish(StagedArtifact artifact)
    {
        // Mark before the call: a store may publish successfully and then surface a late failure.
        recovery.MarkPublishAttempt(artifact);
        store.Publish(artifact);
    }

    [DoesNotReturn]
    private void AbortAndThrow(Exception error)
    {
        state = TransactionState.Aborted;
        ArtifactCleanupResult cleanup = recovery.Cleanup();
        if (cleanup.Errors.Count != 0)
        {
            throw ArtifactPublicationRecovery.CreateCleanupException(
                "Artifact transaction failed and cleanup was incomplete.",
                cleanup,
                error
            );
        }

        if (cleanup.RecoveredPublishedPaths.Count != 0)
        {
            throw ArtifactPublicationRecovery.CreateRecoveredException(error, cleanup);
        }

        ExceptionDispatchInfo.Capture(error).Throw();
        throw new InvalidOperationException("Unreachable artifact-transaction path.");
    }

    private void EnsureOpen()
    {
        if (state != TransactionState.Open)
        {
            throw new InvalidOperationException("Artifact transaction is already terminal.");
        }
    }

    private static ArtifactWriteException OutputSetMismatch(string message)
    {
        return new ArtifactWriteException(ArtifactWriteException.OutputSetMismatch, message);
    }

    private sealed record StagedOutput(ArtifactReference Reference, StagedArtifact Artifact);

    private enum TransactionState
    {
        Open,
        Committed,
        Aborted,
    }
}
