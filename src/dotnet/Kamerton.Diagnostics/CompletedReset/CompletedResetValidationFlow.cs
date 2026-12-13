using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedReset;

/// <summary>Runner-owned source that performs full admission when diagnostics requests a view.</summary>
internal interface IReadOnlyCompletedResetSnapshotSource
{
    CompletedResetStateSnapshot CaptureAuthenticated();
}

internal enum CompletedResetMomentKind
{
    First,
    Second,
}

/// <summary>
/// The pre-reset and post-reset snapshots of one validation, with the event the post-reset one retains.
/// </summary>
internal sealed record CapturedCompletedReset(
    CompletedResetStateSnapshot Before,
    CompletedResetStateSnapshot After,
    CompletedResetEventSnapshot ResetEvent
);

/// <summary>The error translation and snapshot capture that both engines' completed-reset validations share.</summary>
internal static class CompletedResetValidationFlow
{
    /// <summary>Runs one validation and refuses every untyped failure as an input-authentication failure.</summary>
    internal static CompletedResetValidation Guard(Func<CompletedResetValidation> validate)
    {
        try
        {
            return validate();
        }
        catch (DiagnosticException error) when (error.CompletedResetRule is null)
        {
            throw new DiagnosticException(
                CompletedResetValidationRule.InputAuthentication,
                "Completed-reset dependency returned an untyped diagnostic refusal.",
                error
            );
        }
        catch (DiagnosticException)
        {
            throw;
        }
        catch (Exception error)
            when (error is ArgumentException or IndexOutOfRangeException or IOException or OverflowException)
        {
            throw new DiagnosticException(
                CompletedResetValidationRule.InputAuthentication,
                "Completed-reset inputs failed exact coordinate or snapshot authentication.",
                error
            );
        }
    }

    /// <summary>Refuses a request with a missing part before any evidence is read.</summary>
    internal static void RequirePresent<TDescriptor>(CompletedResetValidationRequest<TDescriptor> request)
        where TDescriptor : IGraphParameterMetadata
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Configuration);
        ArgumentNullException.ThrowIfNull(request.ResetPlan);
        ArgumentNullException.ThrowIfNull(request.ExpectedActionIdentitySha256);
        ArgumentNullException.ThrowIfNull(request.Before);
        ArgumentNullException.ThrowIfNull(request.After);
        ArgumentNullException.ThrowIfNull(request.MaterialReplay);
        ArgumentNullException.ThrowIfNull(request.Q8Replay);
    }

    internal static CapturedCompletedReset Capture(
        IReadOnlyCompletedResetSnapshotSource beforeSource,
        IReadOnlyCompletedResetSnapshotSource afterSource
    )
    {
        CompletedResetStateSnapshot before = beforeSource.CaptureAuthenticated()
            ?? throw Failure(
                CompletedResetValidationRule.SnapshotAuthority,
                "Pre-reset snapshot source returned no authenticated snapshot."
            );
        CompletedResetStateSnapshot after = afterSource.CaptureAuthenticated()
            ?? throw Failure(
                CompletedResetValidationRule.SnapshotAuthority,
                "Post-reset snapshot source returned no authenticated snapshot."
            );
        CompletedResetEventSnapshot resetEvent = after.LastResetEvent
            ?? throw Failure(
                CompletedResetValidationRule.EventGenerationBinding,
                "Post-reset snapshot does not retain a completed reset event."
            );
        return new CapturedCompletedReset(before, after, resetEvent);
    }
}
