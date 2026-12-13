using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <content>Loading: authenticate the streamed state and ledger, then close every borrowed source.</content>
internal static partial class OptimizerStateStreamingCodec<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>
{
    internal static OptimizerStateAndLedger<TPlan, TState, TPolicy> Load(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateArtifactSources sources,
        ulong descriptorByteCount,
        string descriptorSha256
    )
    {
        ArgumentNullException.ThrowIfNull(bindings);
        ArgumentNullException.ThrowIfNull(sources);
        try
        {
            return LoadAndCloseSources(bindings, sources, descriptorByteCount, descriptorSha256);
        }
        catch (OptimizerException)
        {
            throw;
        }
        catch (TensorPackConfigurationException error)
        {
            throw new OptimizerException("Persisted optimizer state has an invalid TensorPack contract.", error);
        }
        catch (TensorPackFormatException error)
        {
            throw new OptimizerException("Persisted optimizer-state TensorPack authentication failed.", error);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Optimizer-state load overflowed its bounded representation.", error);
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer-state load allocation failed.", error);
        }
    }

    private static OptimizerStateAndLedger<TPlan, TState, TPolicy> LoadAndCloseSources(
        OptimizerStateBindings<TPlan, TDescriptor, TPayload, TState, TPolicy> bindings,
        OptimizerStateArtifactSources sources,
        ulong descriptorByteCount,
        string descriptorSha256
    )
    {
        Exception? operationError = null;
        try
        {
            return OptimizerStateStreamingAuthentication<
                TPlan,
                TDescriptor,
                TPayload,
                TState,
                TPolicy
            >.LoadAuthenticated(
                OptimizerStateStreamingAuthentication<
                    TPlan,
                    TDescriptor,
                    TPayload,
                    TState,
                    TPolicy
                >.AuthenticateContext(bindings),
                sources,
                descriptorByteCount,
                descriptorSha256
            );
        }
        catch (Exception error)
        {
            operationError = error;
            throw;
        }
        finally
        {
            OptimizerArtifactLifecycle.DisposeSources(sources, operationError);
        }
    }
}
