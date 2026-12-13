using System;
using System.Collections.Generic;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>Concurrent and weak-ownership laws for the private activation-cache epoch.</summary>
public sealed class ActivationCacheRegistryConcurrencyTests
{
    /// <summary>Proves simultaneous close/publication has no live-cache outcome.</summary>
    [Fact]
    public async Task ShouldLeaveCacheTerminalWhenRegistrationRacesClosure()
    {
        // Given: One live graph cache, a fresh epoch, and two synchronized workers.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        ActivationCache cache = CreateCache(fixture, "concurrent-publication");
        ActivationCacheRegistry registry = new();
        using Barrier start = new(participantCount: 2);
        OperatorException? registrationError = null;

        // When: Publication and epoch closure execute concurrently.
        Task register = Task.Run(
            () =>
            {
                _ = start.SignalAndWait(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
                try
                {
                    registry.Register(cache);
                }
                catch (OperatorException error)
                {
                    registrationError = error;
                }
            },
            TestContext.Current.CancellationToken
        );
        Task close = Task.Run(
            () =>
            {
                _ = start.SignalAndWait(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
                registry.Close();
            },
            TestContext.Current.CancellationToken
        );
        await Task.WhenAll(register, close);

        // Then: Either serialized winner is valid, but the cache is always terminal afterward.
        if (registrationError is not null)
        {
            Assert.Equal(OperatorException.StaleOrMissingCache, registrationError.Code);
        }

        Assert.Throws<OperatorException>(() =>
            cache.RequireLiveGeneration(fixture.State.Snapshot.Parameters.ParameterGenerationId)
        );
    }

    /// <summary>Proves cache tracking is weak and periodic sweeping removes a collected lease.</summary>
    [Fact]
    public void ShouldSweepDeadWeakReferenceWhenRegistrationIntervalElapses()
    {
        // Given: One registered cache with no remaining strong owner.
        ActivationCacheRegistry registry = new();
        WeakReference<ActivationCache> collected = RegisterCollectibleCache(registry);
        ForceFullCollection();
        Assert.False(collected.TryGetTarget(out _));

        // When: 255 retained registrations reach the 256-registration sweep boundary.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        List<ActivationCache> retained = [with(capacity: 255)];
        for (int index = 0; index < 255; index++)
        {
            ActivationCache cache = CreateCache(fixture, $"weak-sweep-{index:D3}");
            retained.Add(cache);
            registry.Register(cache);
        }

        // Then: The dead entry is gone and closure invalidates every retained target.
        Assert.Equal(255, TrackedReferenceCount(registry));
        registry.Close();
        foreach (ActivationCache cache in retained)
        {
            Assert.Throws<OperatorException>(() =>
                cache.RequireLiveGeneration(fixture.State.Snapshot.Parameters.ParameterGenerationId)
            );
        }

        GC.KeepAlive(retained);
        GC.KeepAlive(fixture);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference<ActivationCache> RegisterCollectibleCache(ActivationCacheRegistry registry)
    {
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        ActivationCache cache = CreateCache(fixture, "weak-unrooted");
        registry.Register(cache);
        return new WeakReference<ActivationCache>(cache);
    }

    private static ActivationCache CreateCache(TrainingStateFixture fixture, string batchIdentity)
    {
        ModelConfiguration configuration = fixture.Operation.Configuration.ModelConfiguration;
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);
        ComputeParameterRegistry parameters = ComputeParameterRegistry.Create(
            configuration,
            fixture.State.Snapshot.Parameters,
            execution,
            new Model(configuration, execution.Profile)
        );
        TensorView input = TensorView.AdmitContiguous(
            new float[
                checked(fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize * configuration.InputWidth)
            ],
            new TensorShape([
                (ulong)fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize,
                (ulong)configuration.InputWidth,
            ]),
            ElementDType.Binary32
        );
        return GraphForward
            .Execute(
                configuration,
                fixture.Operation.Configuration.WorkloadConfiguration!,
                parameters,
                input,
                batchIdentity,
                execution
            )
            .ActivationCache;
    }

    private static void ForceFullCollection()
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
    }

    private static int TrackedReferenceCount(ActivationCacheRegistry registry)
    {
        FieldInfo field = typeof(ActivationCacheRegistry).GetField(
            "caches",
            BindingFlags.Instance | BindingFlags.NonPublic
        ) ?? throw new InvalidOperationException("Activation-cache weak list field is missing.");
        List<WeakReference<ActivationCache>> references = Assert.IsType<List<WeakReference<ActivationCache>>>(
            field.GetValue(registry)
        );
        return references.Count;
    }
}
