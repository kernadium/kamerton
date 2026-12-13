using System;
using System.IO;
using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TestSupport.Streams;

namespace Kamerton.TestSupport.Execution;

/// <summary>
/// Independent persisted members of one training checkpoint, with the edits the restart authentication tests make
/// to them. An engine's subclass reads its own checkpoint and resumes its own execution from these members.
/// </summary>
internal abstract class PersistedExecutionInputs
{
    private readonly Bytes parameters;
    private readonly Bytes descriptor;
    private readonly Bytes state;
    private readonly Bytes ledger;
    private string descriptorSha;
    private byte[] record;
    private byte[] reset;
    private string? resetSha;

    protected PersistedExecutionInputs(
        Func<Stream> openParameters,
        Func<Stream> openDescriptor,
        Func<Stream> openState,
        Func<Stream> openLedger,
        string parameterSha256,
        InitializationRecord initializationRecord,
        ReadOnlySpan<byte> resetEvent,
        string? resetEventSha256
    )
    {
        parameters = new Bytes(ReadMember(openParameters));
        byte[] descriptorBytes = ReadMember(openDescriptor);
        descriptor = new Bytes(descriptorBytes);
        state = new Bytes(ReadMember(openState));
        ledger = new Bytes(ReadMember(openLedger));
        ParameterSha256 = parameterSha256;
        descriptorSha = InitializationRecordCodec.ComputeSha256(descriptorBytes);
        record = InitializationRecordCodec.Encode(initializationRecord);
        reset = resetEvent.ToArray();
        resetSha = resetEventSha256;
    }

    protected IOptimizerBoundedByteSource Parameters => parameters;

    protected IOptimizerBoundedByteSource Descriptor => descriptor;

    protected IOptimizerBoundedByteSource State => state;

    protected IOptimizerBoundedByteSource Ledger => ledger;

    protected string ParameterSha256 { get; }

    protected string DescriptorSha256 => descriptorSha;

    protected byte[] InitializationRecord => record;

    protected byte[] ResetEvent => reset;

    protected string? ResetEventSha256 => resetSha;

    internal static byte[] ReadMember(Func<Stream> open)
    {
        using Stream input = open();
        using MemoryStream output = new();
        input.CopyTo(output);
        return output.ToArray();
    }

    internal abstract PersistedResumeOutcome ResumeOutcome();

    internal abstract (PersistedResumeOutcome Resumed, string NextParameterGenerationId) ResumeAndTrainNextStep();

    internal void UseFragmentedSources()
    {
        parameters.Fragmented = descriptor.Fragmented = state.Fragmented = ledger.Fragmented = true;
    }

    internal void ChangeExtent(string member, int difference)
    {
        Bytes source = member switch
        {
            "parameters" => parameters,
            "descriptor" => descriptor,
            "state" => state,
            "ledger" => ledger,
            _ => throw new ArgumentOutOfRangeException(nameof(member)),
        };
        source.ExtentDifference = difference;
    }

    internal void ReauthenticateInitialization(bool wrongModel)
    {
        if (wrongModel)
        {
            JsonObject initialization = JsonNode.Parse(record)!.AsObject();
            initialization["model_sha256"] = new string('f', 64);
            record = Canonical(initialization);
        }

        JsonObject generations = JsonNode.Parse(ledger.Payload)!.AsObject();
        generations["initialization_event_identity_sha256"] = wrongModel
            ? InitializationRecordCodec.ComputeSha256(record)
            : new string('f', 64);
        ledger.Payload = Canonical(generations);
        JsonObject outer = JsonNode.Parse(descriptor.Payload)!.AsObject();
        outer["neuron_reset_generation_ledger"]!["sha256"] = InitializationRecordCodec.ComputeSha256(ledger.Payload);
        descriptor.Payload = Canonical(outer);
        descriptorSha = InitializationRecordCodec.ComputeSha256(descriptor.Payload);
    }

    internal void Tamper(string member)
    {
        if (member.StartsWith("reset-", StringComparison.Ordinal))
        {
            TamperReset(member);
            return;
        }

        if (member == "missing-reset")
        {
            reset = [];
            resetSha = null;
            return;
        }

        byte[] bytes = member switch
        {
            "parameters" => parameters.Payload,
            "descriptor" => descriptor.Payload,
            "state" => state.Payload,
            "ledger" => ledger.Payload,
            "record" => record,
            _ => throw new ArgumentOutOfRangeException(nameof(member)),
        };
        bytes[^1] ^= 1;
    }

    private void TamperReset(string member)
    {
        JsonObject value = JsonNode.Parse(reset)!.AsObject();
        string field =
            member == "reset-seed" ? "parameter_seed"
            : member == "reset-root" ? "initialization_event_identity_sha256"
            : "post_neuron_reset_generation_ledger_sha256";
        value[field] = member == "reset-seed" ? "0x0000000000000456" : new string('a', 64);
        reset = Canonical(value);
        resetSha = InitializationRecordCodec.ComputeSha256(reset);
    }

    private static byte[] Canonical(JsonObject value)
    {
        return ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(value.ToJsonString()));
    }

    private sealed class Bytes(byte[] payload) : IOptimizerBoundedByteSource
    {
        internal byte[] Payload { get; set; } = payload;
        internal bool Fragmented { get; set; }
        internal int ExtentDifference { get; set; }
        public ulong ByteCount => checked((ulong)(Payload.Length + ExtentDifference));

        public Stream OpenSource()
        {
            return Fragmented
                ? new FragmentedReadStream(Payload, fragmentByteCount: 7)
                : new MemoryStream(Payload, writable: false);
        }
    }
}

/// <summary>Observed snapshot fields returned after resuming persisted training inputs.</summary>
internal sealed record PersistedResumeOutcome(
    string ParameterGenerationId,
    ulong? UpdateCount,
    InitializationRecord? InitializationRecord
);
