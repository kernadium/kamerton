using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Authenticates three bounded members into one private semantic adoption candidate.</summary>
internal static class OptimizerStateStreamingAuthentication<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>
{
    internal static OptimizerStateCodecContext<TPlan> AuthenticateContext(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings
    )
    {
        string configurationSha256 = OptimizerStateArtifactCodec.RequireSha256(
            bindings.ConfigurationSha256,
            "Configuration"
        );
        _ = OptimizerVariantContract.GetId(bindings.OptimizerConfiguration.OptimizerVariant);
        OptimizerParameterGenerationId parameterGenerationId = TPolicy.AuthenticateParameters(
            bindings.ParameterPlan,
            bindings.ParameterSource
        );
        return new OptimizerStateCodecContext<TPlan>(
            bindings.ParameterPlan,
            bindings.OptimizerConfiguration,
            configurationSha256,
            parameterGenerationId,
            bindings.Compatibility
        );
    }

    internal static void RequireCandidateAuthority(OptimizerStateCodecContext<TPlan> context, TState candidate)
    {
        if (candidate.OptimizerVariant != context.OptimizerConfiguration.OptimizerVariant)
        {
            throw new OptimizerException("Optimizer state candidate variant does not match live configuration.");
        }

        if (!DigestsEqual(candidate.ParameterGenerationId.Value, context.ParameterGenerationId.Value))
        {
            throw new OptimizerException(
                "Optimizer state candidate parameter generation does not match live parameters."
            );
        }
    }

    internal static OptimizerStateAndLedger<TPlan, TState, TPolicy> LoadAuthenticated(
        OptimizerStateCodecContext<TPlan> context,
        OptimizerStateArtifactSources sources,
        ulong descriptorByteCount,
        string descriptorSha256
    )
    {
        OptimizerStateArtifact descriptor = OptimizerStateArtifactCodec.Decode(
            sources.DescriptorBytes,
            descriptorByteCount,
            descriptorSha256
        );
        RequireOuterAuthority(context, descriptor);
        OptimizerArtifactAuthentication.RequireExactPayloadExtent(
            sources.StateTensorPackSource,
            descriptor.StateTensorPack,
            "State TensorPack"
        );
        OptimizerArtifactAuthentication.RequireExactPayloadExtent(
            sources.NeuronResetGenerationLedgerSource,
            descriptor.NeuronResetGenerationLedger,
            "Neuron reset generation ledger"
        );

        NeuronResetGenerationLedger<TPlan, TPolicy> ledger = ReadLedger(
            context,
            sources.NeuronResetGenerationLedgerSource,
            descriptor.NeuronResetGenerationLedger
        );
        TState state = ReadState(context, sources.StateTensorPackSource, descriptor.StateTensorPack);
        return new OptimizerStateAndLedger<TPlan, TState, TPolicy>(state, ledger, descriptor.ConfigurationSha256);
    }

    private static void RequireOuterAuthority(
        OptimizerStateCodecContext<TPlan> context,
        OptimizerStateArtifact descriptor
    )
    {
        descriptor.OptimizerStateCompatibility.RequireCompatible(context.Compatibility);

        if (descriptor.OptimizerVariant != context.OptimizerConfiguration.OptimizerVariant)
        {
            throw new OptimizerException("Persisted optimizer state variant mismatch.");
        }

        if (!DigestsEqual(descriptor.ParameterGenerationId, context.ParameterGenerationId.Value))
        {
            throw new OptimizerException("Persisted optimizer state parameter generation mismatch.");
        }
    }

    private static NeuronResetGenerationLedger<TPlan, TPolicy> ReadLedger(
        OptimizerStateCodecContext<TPlan> context,
        IOptimizerBoundedByteSource source,
        PayloadIdentity identity
    )
    {
        if (
            identity.ByteCount
            > NeuronResetGenerationLedgerStreamingCodec<TPlan, TPolicy>.MaximumByteCount(context.ParameterPlan)
        )
        {
            throw new OptimizerException(
                "Neuron reset generation ledger exceeds its configuration-derived byte bound."
            );
        }

        AuthenticateLedgerIdentity(source, identity);
        using Stream stream = source.OpenSource();
        return NeuronResetGenerationLedgerStreamingCodec<TPlan, TPolicy>.Read(
            context.ParameterPlan,
            stream,
            identity.ByteCount,
            identity.Sha256
        );
    }

    private static void AuthenticateLedgerIdentity(IOptimizerBoundedByteSource source, PayloadIdentity identity)
    {
        using Stream stream = source.OpenSource();
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[64 * 1024];
        ulong remaining = identity.ByteCount;
        while (remaining > 0)
        {
            int requested = checked((int)Math.Min(remaining, (ulong)buffer.Length));
            int read = stream.Read(buffer, 0, requested);
            if (read == 0)
            {
                throw new OptimizerException("Neuron reset generation ledger byte count mismatch.");
            }

            hash.AppendData(buffer, 0, read);
            remaining -= checked((ulong)read);
        }

        bool exactExtent = stream.ReadByte() == -1;
        bool digestMatches = CryptographicOperations.FixedTimeEquals(
            Convert.FromHexString(identity.Sha256),
            hash.GetHashAndReset()
        );
        if (!exactExtent || !digestMatches)
        {
            throw new OptimizerException("Neuron reset generation ledger SHA-256 mismatch.");
        }
    }

    private static TState ReadState(
        OptimizerStateCodecContext<TPlan> context,
        IOptimizerBoundedByteSource source,
        PayloadIdentity identity
    )
    {
        TensorPackResourceBudget budget = OptimizerStateResourceBudget<TPlan, TDescriptor, TPolicy>.Derive(
            context.ParameterPlan,
            context.OptimizerConfiguration.OptimizerVariant
        );
        if (identity.ByteCount != budget.MaximumFileByteCount)
        {
            throw new OptimizerException("State TensorPack byte count disagrees with its exact optimizer inventory.");
        }

        using (Stream authenticationSource = source.OpenSource())
        {
            TensorPackCodec.ValidateTensorPack(authenticationSource, identity.ByteCount, identity.Sha256, budget);
        }

        OptimizerStateStagedRecordSink sink = new(
            OptimizerStateRecordLayout<TPlan, TDescriptor, TPolicy>.CreatePhysical(
                context.ParameterPlan,
                context.OptimizerConfiguration.OptimizerVariant
            )
        );
        try
        {
            using Stream stream = source.OpenSource();
            TensorPackCodec.ReadTensorPack(stream, identity.ByteCount, identity.Sha256, budget, sink);
            return OptimizerRecordCandidateAdmission.FromDecodedRecords<
                TDescriptor,
                TPolicy,
                TPayload,
                TState,
                OptimizerStateRecordAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>
            >(
                new OptimizerStateRecordAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>(
                    context.ParameterPlan,
                    context.OptimizerConfiguration.OptimizerVariant
                ),
                context.ParameterGenerationId,
                sink.GetAuthenticatedRecords()
            );
        }
        finally
        {
            sink.Abort();
        }
    }

    private static bool DigestsEqual(string left, string right)
    {
        return CryptographicOperations.FixedTimeEquals(Convert.FromHexString(left), Convert.FromHexString(right));
    }
}

/// <summary>Authenticated live authorities shared across one persistence operation.</summary>
internal sealed record OptimizerStateCodecContext<TPlan>(
    TPlan ParameterPlan,
    OptimizerConfiguration OptimizerConfiguration,
    string ConfigurationSha256,
    OptimizerParameterGenerationId ParameterGenerationId,
    OptimizerStateCompatibility Compatibility
)
    where TPlan : class;
