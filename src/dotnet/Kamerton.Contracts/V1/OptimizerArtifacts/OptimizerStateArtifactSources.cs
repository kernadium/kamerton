using System;
using System.Collections.Generic;
using System.IO;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>
/// One owned nonpersisted three-member result. Descriptor bytes are resident; contained leases
/// survive stage completion and Dispose releases all source storage after load or publication.
/// </summary>
internal sealed class OptimizerStateArtifactSources : IDisposable
{
    private readonly byte[] descriptorBytes;
    private bool disposed;

    private OptimizerStateArtifactSources(
        byte[] descriptorBytes,
        IOptimizerBoundedByteSource descriptorSource,
        IOptimizerBoundedByteSource stateTensorPackSource,
        IOptimizerBoundedByteSource neuronResetGenerationLedgerSource
    )
    {
        this.descriptorBytes = descriptorBytes;
        DescriptorSource = descriptorSource;
        StateTensorPackSource = RequireNonempty(stateTensorPackSource, "State TensorPack");
        NeuronResetGenerationLedgerSource = RequireNonempty(
            neuronResetGenerationLedgerSource,
            "Neuron reset generation ledger"
        );
        if ((ulong)descriptorBytes.Length != descriptorSource.ByteCount)
        {
            throw new OptimizerException("Descriptor resident bytes disagree with their bounded source extent.");
        }
    }

    internal ReadOnlySpan<byte> DescriptorBytes => descriptorBytes;

    internal IOptimizerBoundedByteSource DescriptorSource { get; }

    internal IOptimizerBoundedByteSource NeuronResetGenerationLedgerSource { get; }

    internal IOptimizerBoundedByteSource StateTensorPackSource { get; }

    /// <summary>Lends reopenable ports to a consuming codec without transferring this owner's storage leases.</summary>
    /// <remarks>The owner must remain undisposed until the borrowed container and all its streams are closed.</remarks>
    internal OptimizerStateArtifactSources Borrow()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return Borrow(DescriptorSource, StateTensorPackSource, NeuronResetGenerationLedgerSource);
    }

    /// <summary>Opens caller-owned ports without taking ownership of their storage.</summary>
    internal static OptimizerStateArtifactSources Borrow(
        IOptimizerBoundedByteSource descriptorSource,
        IOptimizerBoundedByteSource stateSource,
        IOptimizerBoundedByteSource ledgerSource
    )
    {
        ArgumentNullException.ThrowIfNull(descriptorSource);
        ArgumentNullException.ThrowIfNull(stateSource);
        ArgumentNullException.ThrowIfNull(ledgerSource);
        return Open(
            new OptimizerBorrowedByteSource(descriptorSource),
            new OptimizerBorrowedByteSource(stateSource),
            new OptimizerBorrowedByteSource(ledgerSource)
        );
    }

    internal static OptimizerStateArtifactSources FromStageSet(
        IOptimizerArtifactStageSet stageSet,
        ReadOnlySpan<byte> descriptorBytes
    )
    {
        ArgumentNullException.ThrowIfNull(stageSet);
        byte[] capturedDescriptor = CaptureDescriptor(descriptorBytes);
        IOptimizerBoundedByteSource? stateSource = null;
        IOptimizerBoundedByteSource? ledgerSource = null;
        OptimizerMemoryBoundedByteSource? residentDescriptor = null;
        try
        {
            stateSource = stageSet.Reopen(OptimizerArtifactMember.StateTensorPack);
            ledgerSource = stageSet.Reopen(OptimizerArtifactMember.NeuronResetGenerationLedger);
            residentDescriptor = new OptimizerMemoryBoundedByteSource(capturedDescriptor);
            return new OptimizerStateArtifactSources(capturedDescriptor, residentDescriptor, stateSource, ledgerSource);
        }
        catch (Exception operationError)
        {
            CleanupAfterFailure(operationError, residentDescriptor, stateSource, ledgerSource);
            throw;
        }
    }

    internal static OptimizerStateArtifactSources Open(
        IOptimizerBoundedByteSource descriptorSource,
        IOptimizerBoundedByteSource stateTensorPackSource,
        IOptimizerBoundedByteSource neuronResetGenerationLedgerSource
    )
    {
        ArgumentNullException.ThrowIfNull(descriptorSource);
        ArgumentNullException.ThrowIfNull(stateTensorPackSource);
        ArgumentNullException.ThrowIfNull(neuronResetGenerationLedgerSource);
        byte[] descriptorBytes;
        try
        {
            if (
                descriptorSource.ByteCount == 0
                || descriptorSource.ByteCount > OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount
            )
            {
                throw new OptimizerException(
                    "Optimizer state descriptor source extent exceeds the registered metadata cap."
                );
            }

            descriptorBytes = OptimizerBoundedByteSourceReader.ReadExact(
                descriptorSource,
                OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount,
                "Descriptor"
            );
        }
        catch (Exception operationError)
        {
            CleanupAfterFailure(
                operationError,
                descriptorSource,
                stateTensorPackSource,
                neuronResetGenerationLedgerSource
            );
            throw;
        }

        OptimizerMemoryBoundedByteSource residentDescriptor = new(descriptorBytes);
        OptimizerStateArtifactSources result;
        try
        {
            result = new OptimizerStateArtifactSources(
                descriptorBytes,
                residentDescriptor,
                stateTensorPackSource,
                neuronResetGenerationLedgerSource
            );
        }
        catch (Exception operationError)
        {
            CleanupAfterFailure(
                operationError,
                descriptorSource,
                residentDescriptor,
                stateTensorPackSource,
                neuronResetGenerationLedgerSource
            );
            throw;
        }

        try
        {
            DisposeCapturedDescriptorSource(descriptorSource, stateTensorPackSource, neuronResetGenerationLedgerSource);
        }
        catch (Exception operationError)
        {
            CleanupAfterFailure(
                operationError,
                descriptorSource,
                residentDescriptor,
                stateTensorPackSource,
                neuronResetGenerationLedgerSource
            );
            throw;
        }

        return result;
    }

    internal IOptimizerBoundedByteSource GetSource(OptimizerArtifactMember member)
    {
        return member switch
        {
            OptimizerArtifactMember.Descriptor => DescriptorSource,
            OptimizerArtifactMember.StateTensorPack => StateTensorPackSource,
            OptimizerArtifactMember.NeuronResetGenerationLedger => NeuronResetGenerationLedgerSource,
            _ => throw new ArgumentOutOfRangeException(
                nameof(member),
                "Optimizer artifact member is outside the closed set."
            ),
        };
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        List<Exception> errors = [];
        List<object> released = [];
        DisposeOnce(DescriptorSource, released, errors);
        DisposeOnce(StateTensorPackSource, released, errors);
        DisposeOnce(NeuronResetGenerationLedgerSource, released, errors);
        if (errors.Count != 0)
        {
            throw new OptimizerException("Optimizer artifact source cleanup failed.", new AggregateException(errors));
        }

        disposed = true;
    }

    private static byte[] CaptureDescriptor(ReadOnlySpan<byte> descriptorBytes)
    {
        return
            !descriptorBytes.IsEmpty
            && (ulong)descriptorBytes.Length <= OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount
            ? descriptorBytes.ToArray()
            : throw new OptimizerException("Optimizer state descriptor resident bytes must be in [1,1404].");
    }

    private static IOptimizerBoundedByteSource RequireNonempty(IOptimizerBoundedByteSource? source, string role)
    {
        return source is null || source.ByteCount == 0
            ? throw new OptimizerException($"{role} bounded source must be nonempty.")
            : source;
    }

    private static void DisposeCapturedDescriptorSource(
        IOptimizerBoundedByteSource descriptorSource,
        IOptimizerBoundedByteSource stateSource,
        IOptimizerBoundedByteSource ledgerSource
    )
    {
        if (
            ReferenceEquals(descriptorSource, stateSource)
            || ReferenceEquals(descriptorSource, ledgerSource)
            || descriptorSource is not IDisposable disposable
        )
        {
            return;
        }

        disposable.Dispose();
    }

    private static void CleanupAfterFailure(Exception operationError, params IOptimizerBoundedByteSource?[] sources)
    {
        List<Exception> cleanupErrors = [];
        List<object> released = [];
        foreach (IOptimizerBoundedByteSource? source in sources)
        {
            if (source is not null)
            {
                DisposeOnce(source, released, cleanupErrors);
            }
        }

        if (cleanupErrors.Count == 0)
        {
            return;
        }

        List<Exception> causes = [operationError, .. cleanupErrors];
        throw new OptimizerException(
            "Optimizer artifact source construction failed and cleanup was incomplete.",
            new AggregateException(causes)
        );
    }

    private static void DisposeOnce(IOptimizerBoundedByteSource source, List<object> released, List<Exception> errors)
    {
        if (source is not IDisposable disposable || WasReleased(source, released))
        {
            return;
        }

        released.Add(source);
        try
        {
            disposable.Dispose();
        }
        catch (Exception error)
        {
            errors.Add(error);
        }
    }

    private static bool WasReleased(IOptimizerBoundedByteSource source, IReadOnlyList<object> released)
    {
        foreach (object candidate in released)
        {
            if (ReferenceEquals(source, candidate))
            {
                return true;
            }
        }

        return false;
    }
}

/// <summary>Nonowning port forwarding; the caller retains the source storage lifetime.</summary>
internal sealed class OptimizerBorrowedByteSource(IOptimizerBoundedByteSource source) : IOptimizerBoundedByteSource
{
    public ulong ByteCount => source.ByteCount;

    public Stream OpenSource()
    {
        return source.OpenSource();
    }
}

/// <summary>Reads one declared bounded source without trusting seekability or short-read behavior.</summary>
internal static class OptimizerBoundedByteSourceReader
{
    internal static byte[] ReadExact(IOptimizerBoundedByteSource source, ulong maximumByteCount, string role)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (source.ByteCount > maximumByteCount || source.ByteCount > int.MaxValue)
        {
            throw new OptimizerException($"{role} exceeds its bounded in-memory limit.");
        }

        byte[] bytes = new byte[checked((int)source.ByteCount)];
        using Stream stream = source.OpenSource();
        if (!stream.CanRead)
        {
            throw new OptimizerException($"{role} source must be readable.");
        }

        int offset = 0;
        while (offset < bytes.Length)
        {
            int read = stream.Read(bytes, offset, bytes.Length - offset);
            if (read == 0)
            {
                throw new OptimizerException($"{role} ended before its declared extent.");
            }

            offset += read;
        }

        return stream.ReadByte() == -1 ? bytes : throw new OptimizerException($"{role} exceeds its declared extent.");
    }
}

/// <summary>Owned immutable source used by bounded in-memory array adapters.</summary>
internal sealed class OptimizerMemoryBoundedByteSource : IOptimizerOwnedBoundedByteSource
{
    private readonly byte[] bytes;
    private bool disposed;

    internal OptimizerMemoryBoundedByteSource(ReadOnlySpan<byte> source)
    {
        bytes = source.ToArray();
    }

    private OptimizerMemoryBoundedByteSource(byte[] source)
    {
        bytes = source;
    }

    public ulong ByteCount => checked((ulong)bytes.LongLength);

    public Stream OpenSource()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return new MemoryStream(bytes, writable: false);
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        Array.Clear(bytes);
        disposed = true;
    }

    internal static OptimizerMemoryBoundedByteSource TakeOwnership(byte[] source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new OptimizerMemoryBoundedByteSource(source);
    }
}
