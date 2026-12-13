using System;
using System.Collections.Generic;
using System.Threading;
using Kamerton.Educational.Kernels;

namespace Kamerton.Educational.Engine.ActivationCaches;

/// <summary>Closeable generation lease registry; its owning instance never leaves parameters.</summary>
internal sealed class ActivationCacheRegistry
{
    private const int SweepInterval = 256;
    private readonly List<WeakReference<ActivationCache>> caches = [];
    private readonly Lock registryLock = new();
    private bool closed;
    private int registrationsUntilSweep = SweepInterval;

    internal void Register(ActivationCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        lock (registryLock)
        {
            if (closed)
            {
                cache.Invalidate();
                throw new OperatorException(
                    OperatorException.StaleOrMissingCache,
                    "Activation-cache generation was invalidated before cache publication."
                );
            }

            caches.Add(new WeakReference<ActivationCache>(cache));
            registrationsUntilSweep--;
            if (registrationsUntilSweep == 0)
            {
                SweepDeadCaches();
                registrationsUntilSweep = SweepInterval;
            }
        }
    }

    internal void Close()
    {
        lock (registryLock)
        {
            if (closed)
            {
                return;
            }

            closed = true;
            foreach (WeakReference<ActivationCache> reference in caches)
            {
                if (reference.TryGetTarget(out ActivationCache? cache))
                {
                    cache.Invalidate();
                }
            }

            caches.Clear();
        }
    }

    private void SweepDeadCaches()
    {
        for (int index = caches.Count - 1; index >= 0; index--)
        {
            if (!caches[index].TryGetTarget(out _))
            {
                caches.RemoveAt(index);
            }
        }
    }
}
