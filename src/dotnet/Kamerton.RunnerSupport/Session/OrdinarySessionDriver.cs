using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.Session;

/// <summary>Prepared session operation paired with its failure publication callback.</summary>
internal sealed record PreparedOrdinarySession(IOrdinarySessionOperation Operation, Func<Exception, int> Failure);

/// <summary>Admitted session context returned by engine-owned admission before entering the control loop.</summary>
internal sealed record OrdinarySessionContext<TPrepared>(
    TPrepared Prepared,
    SnapshotSourceContext? SourceContext,
    EngineRequest Request,
    ArtifactPublicationPlan PublicationPlan
);

/// <summary>Engine-owned admission, preparation, and error-classification callbacks for ordinary sessions.</summary>
internal sealed record OrdinarySessionCallbacks<TPrepared>(
    Func<OrdinarySessionInvocation, OrdinarySessionOpen, OrdinarySessionContext<TPrepared>> Admit,
    Func<TPrepared, int?> TryPublishUnimplemented,
    Func<OrdinarySessionOpen, TPrepared, PreparedOrdinarySession> PrepareOperation,
    Func<TPrepared, Exception, int> DefaultFailure,
    Func<Exception, bool> IsEngineRuntimeError
);

/// <summary>
/// Shared process-channel capture, source-binding authentication, control-loop execution,
/// and closed exit-code handling for ordinary sessions; dispatch and engine state stay in callbacks.
/// </summary>
internal static class OrdinarySessionDriver
{
    internal static int Run<TPrepared>(string[] arguments, OrdinarySessionCallbacks<TPrepared> callbacks)
    {
        ArgumentNullException.ThrowIfNull(callbacks);
        try
        {
            // Capture and redirect process handles before loading engine owners/providers.
            using OrdinarySessionProcessChannels channels = OrdinarySessionProcessChannels.Capture();
            OrdinarySessionInvocation command = OrdinarySessionInvocation.Parse(arguments);
            OrdinarySessionOpen opening = OrdinarySessionOpen.Read(OrdinarySessionWire.Read(channels.Input));
            OrdinarySessionContext<TPrepared> context = callbacks.Admit(command, opening);
            JsonElement sourceBinding = SnapshotSourceBinding.Validate(
                OrdinarySessionSourceArtifact.Read(
                    command.RequestPath,
                    Environment.GetEnvironmentVariable(OrdinarySessionSourceArtifact.ReferenceEnvironmentVariable)
                ),
                context.SourceContext
            );
            return Execute(channels, opening, context, sourceBinding, callbacks);
        }
        catch (Exception error) when (error is PlatformNotSupportedException or ArgumentException)
        {
            Console.Error.WriteLine(error.Message);
            return ProtocolConstants.UsageOrConfigurationErrorExitCode;
        }
        catch (Exception error)
            when (error is IOException or InvalidDataException or JsonException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine(error.Message);
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
    }

    private static int Execute<TPrepared>(
        OrdinarySessionProcessChannels channels,
        OrdinarySessionOpen opening,
        OrdinarySessionContext<TPrepared> context,
        JsonElement sourceBinding,
        OrdinarySessionCallbacks<TPrepared> callbacks
    )
    {
        if (callbacks.TryPublishUnimplemented(context.Prepared) is int unimplementedExitCode)
        {
            return unimplementedExitCode;
        }

        IOrdinarySessionOperation? operation = null;
        Func<Exception, int> failure = error => callbacks.DefaultFailure(context.Prepared, error);
        try
        {
            PreparedOrdinarySession preparedSession = callbacks.PrepareOperation(opening, context.Prepared);
            operation = preparedSession.Operation;
            failure = preparedSession.Failure;
            OrdinarySessionExecution.Serve(
                channels.Input,
                channels.Output,
                opening,
                context.Request.Verb,
                operation,
                sourceBinding
            );
            return ProtocolConstants.SuccessExitCode;
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or OverflowException
                        or InvalidOperationException
                        or OutOfMemoryException
                || callbacks.IsEngineRuntimeError(error)
            )
        {
            Console.Error.WriteLine(error.Message);
            // A transport failure after successful report-last publication cannot overwrite
            // or relabel that committed ordinary result.
            return File.Exists(context.PublicationPlan.ReportDestination)
                ? ProtocolConstants.IoOrFormatErrorExitCode
                : failure(error);
        }
        finally
        {
            operation?.Dispose();
        }
    }
}
