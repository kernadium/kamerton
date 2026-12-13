using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.RunnerSupport.Publication;

/// <summary>Adopts exactly three optimizer members into the existing report-last transaction.</summary>
internal static class OptimizerArtifactPublication
{
    internal static IReadOnlyList<ArtifactReference> StageOutputs(
        IArtifactPublicationTransaction transaction,
        OptimizerStateArtifactSources sources
    )
    {
        ArgumentNullException.ThrowIfNull(transaction);
        ArgumentNullException.ThrowIfNull(sources);
        Exception? operationError = null;
        try
        {
            return StagePreparedOutputs(transaction, sources);
        }
        catch (Exception error)
        {
            operationError = error;
            throw;
        }
        finally
        {
            DisposeSources(transaction, sources, operationError);
        }
    }

    private static ReadOnlyCollection<ArtifactReference> StagePreparedOutputs(
        IArtifactPublicationTransaction transaction,
        OptimizerStateArtifactSources sources
    )
    {
        RequireExactPlan(transaction);
        PublicationMember[] members = PrepareMembers(transaction, sources);
        ArtifactReference[] references = new ArtifactReference[OptimizerArtifactMemberContract.MemberCount];
        for (int memberIndex = 0; memberIndex < members.Length; memberIndex++)
        {
            PublicationMember member = members[memberIndex];
            references[memberIndex] = StageMember(transaction, member);
            RequireExpectedIdentity(transaction, references[memberIndex], member.ExpectedIdentity);
        }

        return Array.AsReadOnly(references);
    }

    private static void RequireExactPlan(IArtifactPublicationTransaction transaction)
    {
        IReadOnlyList<ArtifactPublicationTarget> outputs = transaction.PublicationPlan.ExpectedOutputs;
        if (outputs.Count != OptimizerArtifactMemberContract.MemberCount)
        {
            throw AbortAfterFailure(transaction, IdentityMismatch());
        }

        for (int memberIndex = 0; memberIndex < outputs.Count; memberIndex++)
        {
            OptimizerArtifactMember member = (OptimizerArtifactMember)memberIndex;
            if (
                !string.Equals(
                    outputs[memberIndex].Declaration.Name,
                    OptimizerArtifactMemberContract.GetName(member),
                    StringComparison.Ordinal
                )
            )
            {
                throw AbortAfterFailure(transaction, IdentityMismatch());
            }
        }
    }

    private static void DisposeSources(
        IArtifactPublicationTransaction transaction,
        OptimizerStateArtifactSources sources,
        Exception? operationError
    )
    {
        try
        {
            sources.Dispose();
        }
        catch (Exception cleanupError)
        {
            throw operationError is null
                ? AbortAfterFailure(transaction, cleanupError)
                : CreateCleanupFailure(operationError, cleanupError);
        }
    }

    private static PublicationMember[] PrepareMembers(
        IArtifactPublicationTransaction transaction,
        OptimizerStateArtifactSources sources
    )
    {
        try
        {
            PayloadIdentity[] identities = DecodeExpectedIdentities(sources);
            OptimizerArtifactMember[] memberKinds =
            [
                OptimizerArtifactMember.Descriptor,
                OptimizerArtifactMember.StateTensorPack,
                OptimizerArtifactMember.NeuronResetGenerationLedger,
            ];
            PublicationMember[] prepared = new PublicationMember[memberKinds.Length];
            for (int memberIndex = 0; memberIndex < memberKinds.Length; memberIndex++)
            {
                OptimizerArtifactMember member = memberKinds[memberIndex];
                IOptimizerBoundedByteSource source = sources.GetSource(member);
                PayloadIdentity identity = identities[memberIndex];
                if (source.ByteCount != identity.ByteCount)
                {
                    throw IdentityMismatch();
                }

                prepared[memberIndex] = new PublicationMember(
                    OptimizerArtifactMemberContract.GetName(member),
                    source,
                    identity
                );
            }

            return prepared;
        }
        catch (Exception error)
        {
            throw AbortAfterFailure(transaction, error);
        }
    }

    private static PayloadIdentity[] DecodeExpectedIdentities(OptimizerStateArtifactSources sources)
    {
        PayloadIdentity descriptorIdentity = PayloadIdentity.Create(sources.DescriptorBytes);
        OptimizerStateArtifact descriptor = OptimizerStateArtifactCodec.Decode(
            sources.DescriptorBytes,
            descriptorIdentity.ByteCount,
            descriptorIdentity.Sha256
        );
        return [descriptorIdentity, descriptor.StateTensorPack, descriptor.NeuronResetGenerationLedger];
    }

    private static void RequireExpectedIdentity(
        IArtifactPublicationTransaction transaction,
        ArtifactReference reference,
        PayloadIdentity expected
    )
    {
        bool matches =
            string.Equals(
                reference.ByteCount,
                expected.ByteCount.ToString(CultureInfo.InvariantCulture),
                StringComparison.Ordinal
            ) && string.Equals(reference.Sha256, expected.Sha256, StringComparison.Ordinal);
        if (matches)
        {
            return;
        }

        throw AbortAfterFailure(transaction, IdentityMismatch());
    }

    private static ArtifactReference StageMember(IArtifactPublicationTransaction transaction, PublicationMember member)
    {
        Stream stream;
        try
        {
            stream = member.Source.OpenSource()
                ?? throw new IOException("Optimizer artifact source returned no reader.");
        }
        catch (Exception openError)
        {
            throw AbortAfterFailure(transaction, openError);
        }

        ArtifactReference reference;
        try
        {
            reference = transaction.StageOutput(member.Name, stream, member.ExpectedIdentity.ByteCount);
        }
        catch (Exception stageError)
        {
            try
            {
                stream.Dispose();
            }
            catch (Exception disposeError)
            {
                throw CreateCleanupFailure(stageError, disposeError);
            }

            throw;
        }

        try
        {
            stream.Dispose();
        }
        catch (Exception disposeError)
        {
            throw AbortAfterFailure(transaction, disposeError);
        }

        return reference;
    }

    private static Exception AbortAfterFailure(IArtifactPublicationTransaction transaction, Exception operationError)
    {
        try
        {
            transaction.Abort();
            return operationError;
        }
        catch (Exception cleanupError)
        {
            return CreateCleanupFailure(operationError, cleanupError);
        }
    }

    private static ArtifactWriteException CreateCleanupFailure(Exception operationError, Exception cleanupError)
    {
        List<string> recoveredPaths = [];
        List<string> manualPaths = [];
        AddRecoveryEvidence(operationError, recoveredPaths, manualPaths);
        AddRecoveryEvidence(cleanupError, recoveredPaths, manualPaths);
        return new ArtifactWriteException(
            ArtifactWriteException.OutputCleanupFailed,
            "Optimizer artifact adoption failed and cleanup was incomplete.",
            new AggregateException(operationError, cleanupError),
            recoveredPaths,
            manualPaths
        );
    }

    private static void AddRecoveryEvidence(Exception error, List<string> recoveredPaths, List<string> manualPaths)
    {
        if (error is not ArtifactWriteException artifactError)
        {
            return;
        }

        AddDistinct(recoveredPaths, artifactError.RecoveredPublishedPaths);
        AddDistinct(manualPaths, artifactError.ManualRecoveryPaths);
    }

    private static void AddDistinct(List<string> destination, IReadOnlyList<string> candidates)
    {
        foreach (string candidate in candidates)
        {
            if (!destination.Contains(candidate))
            {
                destination.Add(candidate);
            }
        }
    }

    private static ArtifactWriteException IdentityMismatch()
    {
        return new ArtifactWriteException(
            ArtifactWriteException.OutputSetMismatch,
            "Optimizer artifact member identity disagrees with its authenticated descriptor."
        );
    }

    private sealed record PublicationMember(
        string Name,
        IOptimizerBoundedByteSource Source,
        PayloadIdentity ExpectedIdentity
    );
}
