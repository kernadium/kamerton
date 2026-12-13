using System;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>Builds ordered replacements, transferring each completed tensor without copying it.</summary>
internal sealed class OptimizedParameterUpdate : IDisposable
{
    private readonly OptimizedParameterRegistry source;
    private readonly OptimizedParameterEntry[] entries;
    private readonly string? transactionIdentity;
    private readonly Func<string>? resolveTransactionIdentity;
    private ParameterGenerationFingerprint? fingerprint;
    private Task fingerprintTask = Task.CompletedTask;
    private ParameterGenerationId? completedContentIdentity;
    private float[]? pending;
    private int parameterIndex;
    private int elementOffset;
    private bool completed;
    private bool disposed;

    internal OptimizedParameterUpdate(OptimizedParameterRegistry source, string? transactionIdentity = null)
    {
        this.source = source ?? throw new ArgumentNullException(nameof(source));
        entries = new OptimizedParameterEntry[source.Count];
        this.transactionIdentity = transactionIdentity;
    }

    internal OptimizedParameterUpdate(OptimizedParameterRegistry source, Func<string> resolveTransactionIdentity)
    {
        this.source = source ?? throw new ArgumentNullException(nameof(source));
        entries = new OptimizedParameterEntry[source.Count];
        this.resolveTransactionIdentity = resolveTransactionIdentity
            ?? throw new ArgumentNullException(nameof(resolveTransactionIdentity));
    }

    internal void Write(int index, ulong offset, ReadOnlySpan<float> values)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (
            completed
            || index != parameterIndex
            || index == source.Count
            || offset != (ulong)elementOffset
            || values.IsEmpty
        )
        {
            throw new ArgumentException("Parameter blocks must be nonempty, ordered, and written once.");
        }

        OptimizedParameterEntry entry = source[index];
        TensorShape shape = entry.Tensor.Descriptor.Shape;
        ulong count = shape.ElementCount;
        if ((ulong)values.Length > count - offset)
        {
            throw new ArgumentException("Parameter block exceeds its tensor extent.");
        }

        KernelGuard.RequireFinite(values, "Updated parameter block");
        pending ??=
            offset == 0UL && (ulong)values.Length == count
                ? FloatTensor.AllocateUninitialized(shape, "Updated parameter")
                : FloatTensor.Allocate(shape, "Updated parameter");

        values.CopyTo(pending.AsSpan(elementOffset));
        elementOffset += values.Length;
        if ((ulong)elementOffset == count)
        {
            FloatTensor tensor = FloatTensor.TakeValidatedOwnership(pending, shape, "Updated parameter");
            entries[index] = new OptimizedParameterEntry(entry.Name, TensorViewBinding.Create(tensor));
            pending = null;
            parameterIndex++;
            elementOffset = 0;
            EnqueueFingerprint(entry.Name.CanonicalName, tensor);
        }
    }

    internal OptimizedParameterRegistry Complete(ParameterGenerationId? resetGeneration = null)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (completed || parameterIndex != entries.Length)
        {
            throw new ArgumentException("Parameter update is incomplete or already completed.");
        }

        if (
            resetGeneration is not null
            && (
                resetGeneration == source.ParameterGenerationId
                || transactionIdentity is not null
                || resolveTransactionIdentity is not null
            )
        )
        {
            throw new ArgumentException("A reset completion requires a fresh, unambiguous event-derived generation.");
        }

        string? resolvedTransactionIdentity = transactionIdentity ?? resolveTransactionIdentity?.Invoke();
        ParameterGenerationId contentIdentity = CompleteFingerprint();
        OptimizedParameterRegistry result = OptimizedParameterRegistry.CreateUpdated(
            source,
            entries,
            resolvedTransactionIdentity,
            resetGeneration,
            contentIdentity
        );
        completed = true;
        return result;
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        disposed = true;
        if (!fingerprintTask.IsCompleted)
        {
            fingerprintTask
                .ContinueWith(
                    static prior => _ = prior.Exception,
                    CancellationToken.None,
                    TaskContinuationOptions.ExecuteSynchronously,
                    TaskScheduler.Default
                )
                .GetAwaiter()
                .GetResult();
        }
        else if (fingerprintTask.IsFaulted)
        {
            _ = fingerprintTask.Exception;
        }

        fingerprint?.Dispose();
        fingerprint = null;
    }

    private void EnqueueFingerprint(string canonicalName, FloatTensor tensor)
    {
        ParameterGenerationFingerprint target = fingerprint ??= new ParameterGenerationFingerprint();
        // Chain completed immutable tensors in exact canonical order on one background worker at a time.
        fingerprintTask = fingerprintTask.ContinueWith(
            static (prior, state) =>
            {
                prior.GetAwaiter().GetResult();
                FingerprintWorkItem item = (FingerprintWorkItem)state!;
                item.Fingerprint.Append(item.CanonicalName, item.Tensor.Shape, item.Tensor.Values);
            },
            new FingerprintWorkItem(target, canonicalName, tensor),
            CancellationToken.None,
            TaskContinuationOptions.None,
            TaskScheduler.Default
        );
    }

    private ParameterGenerationId CompleteFingerprint()
    {
        fingerprintTask.GetAwaiter().GetResult();
        if (completedContentIdentity is null)
        {
            ParameterGenerationFingerprint activeFingerprint = fingerprint
                ?? throw new InvalidOperationException("Parameter generation fingerprint is missing.");
            completedContentIdentity = activeFingerprint.Complete(entries.Length);
            fingerprint = null;
        }

        return completedContentIdentity;
    }

    private sealed record FingerprintWorkItem(
        ParameterGenerationFingerprint Fingerprint,
        string CanonicalName,
        FloatTensor Tensor
    );
}
