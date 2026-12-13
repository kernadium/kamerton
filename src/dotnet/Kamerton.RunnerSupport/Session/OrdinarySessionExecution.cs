using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Session;

/// <summary>Whether an admitted ordinary session requires its exact allowance or any positive prefix.</summary>
internal enum OrdinarySessionCompletionPolicy
{
    ExactDeclaredWork,
    PositivePrefixWithinLimit,
}

/// <summary>Bounded ordinary control sequencing, never engine dispatch, timing or numerical work.</summary>
internal static class OrdinarySessionExecution
{
    private static readonly string[] EmptyFields = ["kind", "sequence"];
    private static readonly string[] RunFields = ["kind", "sequence", "work_count"];

    internal static void Serve(
        Stream input,
        Stream output,
        OrdinarySessionOpen opening,
        string verb,
        IOrdinarySessionOperation operation,
        JsonElement sourceBinding
    )
    {
        RequireAllowance(verb, opening.WorkLimit, operation.WorkLimit, operation.CompletionPolicy);
        if (sourceBinding.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("READY requires the captured verified source carrier.");
        }
        OrdinarySessionWire.Write(
            output,
            new
            {
                kind = "ready",
                sequence = 0,
                session_id = opening.SessionId,
                initial_request_sha256 = opening.RequestSha256,
                source_binding = sourceBinding,
                session_work_limit = opening.WorkLimit,
            }
        );
        ServeCommands(input, output, opening, operation);
    }

    internal static void RequireAllowance(string verb, int declared, int actual, OrdinarySessionCompletionPolicy policy)
    {
        if (verb is not ("train" or "forward"))
        {
            throw new ArgumentException("Ordinary sessions support only train and forward.");
        }
        bool positivePrefix = policy == OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit;
        int maximum = positivePrefix
            ? ForwardSequenceContract.MaximumSessionWorkLimit
            : ForwardSequenceContract.MaximumDistinctInputs;
        if (declared != actual || actual is < 1 || actual > maximum)
        {
            throw new ArgumentException(
                positivePrefix
                    ? "OPEN maximum must equal the admitted session allowance within its safety bound."
                    : "OPEN allowance must equal the complete admitted ordinary prefix within its existing cap."
            );
        }
    }

    private static void ServeCommands(
        Stream input,
        Stream output,
        OrdinarySessionOpen opening,
        IOrdinarySessionOperation operation
    )
    {
        int completed = 0;
        int attempted = 0;
        for (long sequence = 1; sequence <= OrdinarySessionJson.MaximumSafeInteger; sequence++)
        {
            JsonElement frame = OrdinarySessionJson.Parse(OrdinarySessionWire.Read(input));
            RequireSequence(frame, sequence);
            string? kind = frame.GetProperty("kind").GetString();
            switch (kind)
            {
                case "empty":
                    OrdinarySessionJson.RequireFields(frame, EmptyFields);
                    OrdinarySessionWire.Write(
                        output,
                        new
                        {
                            kind = "empty",
                            sequence,
                            session_id = opening.SessionId,
                        }
                    );
                    break;
                case "run":
                    OrdinarySessionJson.RequireFields(frame, RunFields);
                    int count = checked(
                        (int)OrdinarySessionJson.Integer(frame.GetProperty("work_count"), 1, opening.WorkLimit)
                    );
                    attempted = checked(attempted + count);
                    if (attempted > opening.WorkLimit)
                    {
                        throw new ArgumentException("RUN exceeds the immutable cumulative ordinary work allowance.");
                    }
                    operation.Run(count);
                    completed = checked(completed + count);
                    OrdinarySessionWire.Write(
                        output,
                        new
                        {
                            kind = "completed",
                            sequence,
                            session_id = opening.SessionId,
                            completed_work = count,
                            completed_total_work = completed,
                        }
                    );
                    break;
                case "finish":
                    Finish(input, output, frame, opening, operation, sequence, completed);
                    return;
                default:
                    throw new JsonException("Unknown ordinary session control kind.");
            }
        }
        throw new JsonException("Ordinary session sequence exhausted its exact integer domain.");
    }

    private static void Finish(
        Stream input,
        Stream output,
        JsonElement frame,
        OrdinarySessionOpen opening,
        IOrdinarySessionOperation operation,
        long sequence,
        int completed
    )
    {
        OrdinarySessionJson.RequireFields(frame, EmptyFields);
        bool positivePrefix = operation.CompletionPolicy == OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit;
        bool complete =
            completed == opening.WorkLimit || (positivePrefix && completed > 0 && completed < opening.WorkLimit);
        if (!complete)
        {
            throw new ArgumentException(
                positivePrefix
                    ? "FINISH requires positive completed session work within the declared maximum."
                    : "FINISH requires the exact complete declared ordinary prefix."
            );
        }
        // FINISH is terminal: the parent half-closes stdin after that complete frame,
        // while continuing to drain stdout/stderr. No trailing bytes may be ignored.
        if (input.ReadByte() != -1)
        {
            throw new InvalidDataException("Unexpected bytes follow ordinary FINISH.");
        }
        ArtifactReference report = operation.Finish();
        OrdinarySessionWire.Write(
            output,
            new
            {
                kind = "finished",
                sequence,
                session_id = opening.SessionId,
                completed_total_work = completed,
                report,
            }
        );
    }

    private static void RequireSequence(JsonElement frame, long expected)
    {
        if (
            frame.ValueKind != JsonValueKind.Object
            || !frame.TryGetProperty("kind", out JsonElement kind)
            || kind.ValueKind != JsonValueKind.String
            || !frame.TryGetProperty("sequence", out JsonElement sequence)
            || OrdinarySessionJson.Integer(sequence, 1, OrdinarySessionJson.MaximumSafeInteger) != expected
        )
        {
            throw new JsonException("Ordinary session controls must increment sequence exactly once.");
        }
    }
}
