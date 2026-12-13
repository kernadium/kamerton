using System;
using System.Numerics;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;

namespace Kamerton.Optimized.Runner.Training;

/// <summary>One atomically adopted parameter, optimizer, and graph-execution generation.</summary>
internal sealed record OptimizedTrainingSnapshot<TStorage>(
    OptimizedParameterRegistry Parameters,
    OptimizerState OptimizerState,
    OptimizedGraphEngine<TStorage> Engine,
    InitializationRecord InitializationRecord,
    string SourceConfigurationSha256,
    NeuronResetGenerationLedger GenerationLedger,
    NeuronResetEvent? LastResetEvent
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>One complete typed training step; this is not a new wire-format result.</summary>
internal sealed record OptimizedTrainingStepResult<TStorage>(
    OptimizedGraphForwardResult<TStorage> Forward,
    OptimizedGraphBackwardResult<TStorage> Backward,
    OptimizedTrainingSnapshot<TStorage> Snapshot,
    string SourceStateConfigurationSha256
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Runner-owned composition; neither numerical sibling depends on the other.</summary>
internal sealed partial class OptimizedTrainingState<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly Lock operationLock = new();
    private readonly SimdGemmWorkspace gemmWorkspace = new();
    private readonly Func<MaterializationLimit?> queryTrainingLimit;
    private readonly ConfigurationRecord configuration;
    private readonly ParameterShapePlan parameterPlan;
    private readonly OptimizerConfiguration optimizerConfiguration;
    private readonly string configurationSha256;
    private OptimizedTrainingSnapshot<TStorage> snapshot;
    private int admittedGemmWorkers;
    private bool resetInProgress;

    internal OptimizedTrainingState(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        OptimizerState optimizerState,
        NeuronResetGenerationLedger generationLedger,
        InitializationRecord initializationRecord,
        Func<MaterializationLimit?>? queryLimit = null,
        int admittedGemmWorkers = 0
    )
    {
        ArgumentOutOfRangeException.ThrowIfNegative(admittedGemmWorkers);
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        optimizerConfiguration = configuration.OptimizerConfiguration
            ?? throw new OptimizerException("Training requires an optimizer configuration.");
        ArgumentNullException.ThrowIfNull(parameters);
        queryTrainingLimit = queryLimit ?? (() => MaterializationCapacity.HostLimit());
        this.admittedGemmWorkers = admittedGemmWorkers;
        parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        snapshot = Authenticate(
            parameters,
            optimizerState,
            initializationRecord,
            configurationSha256,
            generationLedger,
            null
        );
    }

    internal OptimizedTrainingSnapshot<TStorage> Snapshot => Volatile.Read(ref snapshot);

    internal OptimizedTrainingSnapshot<TStorage> ApplyOptimizer(
        OptimizedGradientRegistry gradients,
        FreezeSelection freezeSelection,
        OptimizedPhaseIdentity? phase = null
    )
    {
        ArgumentNullException.ThrowIfNull(gradients);
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (operationLock)
        {
            RequireNoResetInProgress();
            OptimizedTrainingSnapshot<TStorage> next = BuildOptimizerSnapshot(
                gradients,
                freezeSelection,
                phase?.ConfigurationSha256 ?? configurationSha256,
                phase
            );
            Adopt(next);
            return next;
        }
    }

    internal OptimizedExecutionSnapshot ApplyOptimizerSnapshot(
        OptimizedGradientRegistry gradients,
        FreezeSelection freezeSelection
    )
    {
        ArgumentNullException.ThrowIfNull(gradients);
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (operationLock)
        {
            RequireNoResetInProgress();
            OptimizedTrainingSnapshot<TStorage> next = BuildOptimizerSnapshot(
                gradients,
                freezeSelection,
                configurationSha256
            );
            OptimizedExecutionSnapshot result = new(
                next.Parameters,
                next.OptimizerState.CohortAges.UpdateCount,
                snapshot.SourceConfigurationSha256
            );
            Adopt(next);
            return result;
        }
    }

    private OptimizedTrainingSnapshot<TStorage> BuildOptimizerSnapshot(
        OptimizedGradientRegistry gradients,
        FreezeSelection freezeSelection,
        string producingConfigurationSha256,
        OptimizedPhaseIdentity? phase = null
    )
    {
        if (!ReferenceEquals(gradients.SourceParameters, snapshot.Parameters))
        {
            throw new OptimizerException("Gradients do not own the current training parameter registry.");
        }

        OptimizedTrainingSnapshot<TStorage> currentSnapshot = snapshot;
        Task<string> transactionIdentityTask = Task.Run(() =>
        {
            string identity = OptimizerTransactionIdentity.Apply(
                configurationSha256,
                parameterPlan,
                currentSnapshot,
                gradients,
                freezeSelection
            );
            return phase?.Bind(identity) ?? identity;
        });
        OptimizerStepCandidate candidate;
        try
        {
            using OptimizerParameterUpdateTransactionAdapter transaction = new(currentSnapshot.Parameters, () =>
                transactionIdentityTask.GetAwaiter().GetResult()
            );
            candidate = OptimizerStep.Apply(
                parameterPlan,
                optimizerConfiguration,
                new OptimizerStepRequest(
                    new OptimizerParameterSourceAdapter(currentSnapshot.Parameters),
                    new OptimizerGradientSourceAdapter(gradients),
                    currentSnapshot.OptimizerState,
                    freezeSelection
                ),
                transaction
            );
        }
        catch
        {
            // Join the overlapped identity task before surfacing any failure, keeping its refusal first.
            _ = transactionIdentityTask.GetAwaiter().GetResult();
            throw;
        }
        return candidate.ParameterSource is OptimizerParameterSourceAdapter source
            ? Authenticate(
                source.Registry,
                candidate.OptimizerState,
                snapshot.InitializationRecord,
                producingConfigurationSha256,
                snapshot.GenerationLedger,
                snapshot.LastResetEvent
            )
            : throw new OptimizerException("Optimizer candidate did not retain its runner parameter owner.");
    }

    private void Adopt(OptimizedTrainingSnapshot<TStorage> next)
    {
        snapshot.Engine.InvalidateActivationCache();
        Volatile.Write(ref snapshot, next);
    }

    private OptimizedTrainingSnapshot<TStorage> Authenticate(
        OptimizedParameterRegistry parameters,
        OptimizerState optimizerState,
        InitializationRecord initializationRecord,
        string sourceConfigurationSha256,
        NeuronResetGenerationLedger generationLedger,
        NeuronResetEvent? lastResetEvent
    )
    {
        ArgumentNullException.ThrowIfNull(generationLedger);
        ArgumentNullException.ThrowIfNull(initializationRecord);
        _ = OptimizerStateArtifactCodec.RequireSha256(sourceConfigurationSha256, "Source configuration");
        initializationRecord.RequireLineage(
            configuration.ModelConfiguration,
            generationLedger.InitializationEventIdentitySha256
        );
        generationLedger.Validate(parameterPlan);
        parameters.RequireBinding(configuration);
        OptimizerState authenticated = OptimizerStateAdmission.Authenticate(
            parameterPlan,
            optimizerConfiguration.OptimizerVariant,
            OptimizerParameterGenerationId.Parse(parameters.ParameterGenerationId.Value),
            optimizerState
        );
        return new OptimizedTrainingSnapshot<TStorage>(
            parameters,
            authenticated,
            new OptimizedGraphEngine<TStorage>(configuration, parameters),
            initializationRecord,
            sourceConfigurationSha256,
            generationLedger,
            lastResetEvent
        );
    }
}
