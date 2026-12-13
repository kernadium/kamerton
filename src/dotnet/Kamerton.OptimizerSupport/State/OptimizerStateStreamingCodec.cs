using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Primary bounded persistence whose returned completed-source leases own cleanup.</summary>
internal static partial class OptimizerStateStreamingCodec<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>
{
    internal static PayloadIdentity StageInitialState(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        TState optimizerState,
        IOptimizerArtifactStageSet stageSet
    )
    {
        ArgumentNullException.ThrowIfNull(bindings);
        ArgumentNullException.ThrowIfNull(optimizerState);
        ArgumentNullException.ThrowIfNull(stageSet);
        try
        {
            OptimizerStateCodecContext<TPlan> context = OptimizerStateStreamingAuthentication<
                TPlan,
                TDescriptor,
                TPayload,
                TState,
                TPolicy
            >.AuthenticateContext(bindings);
            OptimizerStateStreamingAuthentication<
                TPlan,
                TDescriptor,
                TPayload,
                TState,
                TPolicy
            >.RequireCandidateAuthority(context, optimizerState);
            return StageState(context, optimizerState, stageSet);
        }
        catch (Exception error)
        {
            OptimizerArtifactLifecycle.AbortAfterFailure(stageSet, error);
            throw MapDumpFailure(error);
        }
    }

    internal static OptimizerStateArtifactSources CompleteInitializationDump(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate,
        IOptimizerArtifactStageSet stageSet,
        PayloadIdentity stateIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(bindings);
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(stageSet);
        ArgumentNullException.ThrowIfNull(stateIdentity);
        try
        {
            OptimizerStateCodecContext<TPlan> context = OptimizerStateStreamingAuthentication<
                TPlan,
                TDescriptor,
                TPayload,
                TState,
                TPolicy
            >.AuthenticateContext(bindings);
            OptimizerStateStreamingAuthentication<
                TPlan,
                TDescriptor,
                TPayload,
                TState,
                TPolicy
            >.RequireCandidateAuthority(context, candidate.OptimizerState);
            return CompleteDumpCore(context, candidate, stageSet, stateIdentity);
        }
        catch (Exception error)
        {
            OptimizerArtifactLifecycle.AbortAfterFailure(stageSet, error);
            throw MapDumpFailure(error);
        }
    }

    internal static OptimizerStateArtifactSources CompleteRootInitializationDump(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        TState optimizerState,
        string initializationRecordSha256,
        IOptimizerArtifactStageSet stageSet,
        PayloadIdentity stateIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(bindings);
        ArgumentNullException.ThrowIfNull(optimizerState);
        return CompleteInitializationDump(
            bindings,
            new OptimizerStateAndLedger<TPlan, TState, TPolicy>(
                optimizerState,
                NeuronResetGenerationLedger<TPlan, TPolicy>.CreateRoot(initializationRecordSha256),
                bindings.ConfigurationSha256
            ),
            stageSet,
            stateIdentity
        );
    }

    internal static OptimizerStateArtifactSources Dump(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate,
        IOptimizerArtifactStageSet stageSet
    )
    {
        ArgumentNullException.ThrowIfNull(bindings);
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(stageSet);
        try
        {
            return DumpCore(bindings, candidate, stageSet);
        }
        catch (Exception error)
        {
            OptimizerArtifactLifecycle.AbortAfterFailure(stageSet, error);
            throw MapDumpFailure(error);
        }
    }

    private static OptimizerStateArtifactSources DumpCore(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate,
        IOptimizerArtifactStageSet stageSet
    )
    {
        OptimizerStateCodecContext<TPlan> context = OptimizerStateStreamingAuthentication<
            TPlan,
            TDescriptor,
            TPayload,
            TState,
            TPolicy
        >.AuthenticateContext(bindings);
        OptimizerStateStreamingAuthentication<TPlan, TDescriptor, TPayload, TState, TPolicy>.RequireCandidateAuthority(
            context,
            candidate.OptimizerState
        );
        PayloadIdentity stateIdentity = StageState(context, candidate.OptimizerState, stageSet);
        return CompleteDumpCore(context, candidate, stageSet, stateIdentity);
    }

    private static OptimizerStateArtifactSources CompleteDumpCore(
        OptimizerStateCodecContext<TPlan> context,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate,
        IOptimizerArtifactStageSet stageSet,
        PayloadIdentity stateIdentity
    )
    {
        PayloadIdentity ledgerIdentity = StageLedger(context, candidate, stageSet);
        OptimizerStateArtifact descriptor = new(
            candidate.SourceConfigurationSha256,
            context.Compatibility,
            context.OptimizerConfiguration.OptimizerVariant,
            context.ParameterGenerationId.Value,
            stateIdentity,
            ledgerIdentity
        );
        byte[] descriptorBytes = OptimizerStateArtifactCodec.Encode(descriptor);
        PayloadIdentity descriptorIdentity = OptimizerArtifactLifecycle.StageBytes(
            stageSet,
            OptimizerArtifactMember.Descriptor,
            descriptorBytes
        );
        RequireIdentity(PayloadIdentity.Create(descriptorBytes), descriptorIdentity, "Descriptor");

        using (
            OptimizerStateArtifactSources verificationSources = OptimizerStateArtifactSources.FromStageSet(
                stageSet,
                descriptorBytes
            )
        )
        {
            _ = OptimizerStateStreamingAuthentication<TPlan, TDescriptor, TPayload, TState, TPolicy>.LoadAuthenticated(
                context,
                verificationSources,
                descriptorIdentity.ByteCount,
                descriptorIdentity.Sha256
            );
        }

        OptimizerStateArtifactSources resultSources = OptimizerStateArtifactSources.FromStageSet(
            stageSet,
            descriptorBytes
        );
        return OptimizerArtifactLifecycle.CompleteOrDispose(stageSet, resultSources);
    }

    private static PayloadIdentity StageState(
        OptimizerStateCodecContext<TPlan> context,
        TState optimizerState,
        IOptimizerArtifactStageSet stageSet
    )
    {
        TensorPackResourceBudget budget = OptimizerStateResourceBudget<TPlan, TDescriptor, TPolicy>.Derive(
            context.ParameterPlan,
            context.OptimizerConfiguration.OptimizerVariant
        );
        OptimizerTensorPackStageDestination destination = new(stageSet, budget.MaximumFileByteCount);
        TensorPackWriteResult result = TensorPackCodec.StageTensorPack(
            destination,
            OptimizerStateRecordSources<TPlan, TDescriptor, TPayload, TState, TPolicy>.Create(
                context.ParameterPlan,
                optimizerState
            ),
            budget
        );
        PayloadIdentity identity = destination.RequireSealedIdentity();
        RequireIdentity(new PayloadIdentity(result.ByteCount, result.Sha256), identity, "State TensorPack");
        return identity;
    }

    private static PayloadIdentity StageLedger(
        OptimizerStateCodecContext<TPlan> context,
        OptimizerStateAndLedger<TPlan, TState, TPolicy> candidate,
        IOptimizerArtifactStageSet stageSet
    )
    {
        ulong byteCount = NeuronResetGenerationLedgerStreamingCodec<TPlan, TPolicy>.Measure(
            context.ParameterPlan,
            candidate.NeuronResetGenerationLedger
        );
        IOptimizerBoundedByteSink sink = stageSet.BeginExact(
            OptimizerArtifactMember.NeuronResetGenerationLedger,
            byteCount
        );
        PayloadIdentity expectedIdentity;
        using (Stream destination = sink.OpenDestination())
        {
            expectedIdentity = NeuronResetGenerationLedgerStreamingCodec<TPlan, TPolicy>.Write(
                context.ParameterPlan,
                candidate.NeuronResetGenerationLedger,
                destination
            );
            destination.Flush();
        }

        PayloadIdentity observedIdentity = stageSet.Seal(OptimizerArtifactMember.NeuronResetGenerationLedger);
        RequireIdentity(expectedIdentity, observedIdentity, "Neuron reset generation ledger");
        return expectedIdentity;
    }

    private static void RequireIdentity(PayloadIdentity expected, PayloadIdentity observed, string role)
    {
        bool digestMatches = CryptographicOperations.FixedTimeEquals(
            Convert.FromHexString(expected.Sha256),
            Convert.FromHexString(observed.Sha256)
        );
        if (expected.ByteCount != observed.ByteCount || !digestMatches)
        {
            throw new OptimizerException($"{role} staged identity mismatch.");
        }
    }

    private static Exception MapDumpFailure(Exception error)
    {
        return error switch
        {
            OptimizerException => error,
            TensorPackConfigurationException => new OptimizerException(
                "Optimizer state could not be encoded as TensorPack.",
                error
            ),
            TensorPackFormatException => new OptimizerException("Optimizer state self-validation failed.", error),
            OverflowException => new OptimizerException(
                "Optimizer-state dump overflowed its bounded representation.",
                error
            ),
            OutOfMemoryException => new OptimizerException("Optimizer-state dump allocation failed.", error),
            _ => error,
        };
    }
}
