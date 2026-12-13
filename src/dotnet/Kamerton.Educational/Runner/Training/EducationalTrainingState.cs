using System;
using System.Collections.Generic;
using System.Threading;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Strict;

namespace Kamerton.Educational.Runner.Training;

/// <summary>Serializes complete candidate construction and adopts one snapshot reference.</summary>
internal sealed partial class EducationalTrainingState
{
    private readonly Lock adoptionLock = new();
    private readonly AdmittedConfiguration configuration;
    private readonly OptimizerConfiguration optimizerConfiguration;
    private readonly ParameterShapePlan parameterPlan;
    private readonly EducationalOptimizer optimizer;
    private readonly Trainer trainer;
    private EducationalTrainingSnapshot currentSnapshot;
    private bool resetInProgress;

    internal EducationalTrainingState(
        AdmittedConfiguration configuration,
        ParameterRegistry parameters,
        OptimizerState optimizerState,
        NeuronResetGenerationLedger generationLedger,
        InitializationRecord initializationRecord
    )
    {
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        optimizerConfiguration = configuration.OptimizerConfiguration
            ?? throw new OptimizerException("Training state requires an admitted optimizer configuration.");
        parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        ArgumentNullException.ThrowIfNull(generationLedger);
        byte[] generationLedgerPayload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, generationLedger);
        currentSnapshot = EducationalTrainingSnapshot.CreateAuthenticated(
            parameterPlan,
            optimizerConfiguration,
            parameters,
            optimizerState,
            initializationRecord,
            configuration.ConfigurationSha256,
            generationLedger,
            generationLedgerPayload,
            NeuronResetGenerationLedgerCodec.Hash(generationLedgerPayload),
            resetEvent: null,
            resetEventPayload: [],
            resetEventSha256: null
        );
        optimizer = new EducationalOptimizer(optimizerConfiguration, parameterPlan);
        parameterPlan = optimizer.ParameterPlan;
        trainer = new Trainer(this);
    }

    internal EducationalTrainingSnapshot Snapshot => Volatile.Read(ref currentSnapshot);

    internal EducationalTrainingState(AdmittedConfiguration configuration, EducationalTrainingSnapshot snapshot)
    {
        this.configuration = configuration;
        optimizerConfiguration = configuration.OptimizerConfiguration
            ?? throw new OptimizerException("Training requires an optimizer configuration.");
        parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        currentSnapshot = snapshot;
        optimizer = new EducationalOptimizer(optimizerConfiguration, parameterPlan);
        parameterPlan = optimizer.ParameterPlan;
        trainer = new Trainer(this);
    }

    internal EducationalTrainingSnapshot ApplyOptimizer(
        GradientRegistry gradients,
        FreezeSelection freezeSelection,
        OptimizerPhaseIdentity? phase = null
    )
    {
        ArgumentNullException.ThrowIfNull(gradients);
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (adoptionLock)
        {
            RequireNoResetInProgress();
            try
            {
                EducationalTrainingSnapshot nextSnapshot = PrepareOptimizerSnapshot(
                    currentSnapshot,
                    gradients,
                    freezeSelection,
                    phase?.ConfigurationSha256 ?? configuration.ConfigurationSha256,
                    phase
                );
                InvalidateActivationCaches();
                Volatile.Write(ref currentSnapshot, nextSnapshot);
                return nextSnapshot;
            }
            catch (OutOfMemoryException error)
            {
                throw new OptimizerException("Optimizer snapshot allocation failed before adoption.", error);
            }
        }
    }

    internal EducationalTrainingSnapshot ResetNeurons(
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256,
        INeuronResetMaterialProvider materialProvider
    )
    {
        ArgumentNullException.ThrowIfNull(selectedCoordinates);
        ArgumentNullException.ThrowIfNull(actionIdentitySha256);
        ArgumentNullException.ThrowIfNull(materialProvider);
        lock (adoptionLock)
        {
            RequireNoResetInProgress();
            resetInProgress = true;
            try
            {
                EducationalTrainingSnapshot nextSnapshot = PrepareResetSnapshot(
                    currentSnapshot,
                    selectedCoordinates,
                    actionIdentitySha256,
                    policyIdentitySha256,
                    materialProvider
                );
                InvalidateActivationCaches();
                Volatile.Write(ref currentSnapshot, nextSnapshot);
                return nextSnapshot;
            }
            catch (OutOfMemoryException error)
            {
                throw new OptimizerException("Neuron-reset snapshot allocation failed before adoption.", error);
            }
            finally
            {
                resetInProgress = false;
            }
        }
    }

    /// <summary>
    /// Prepares native compute storage and the returned view before adopting the existing reset transaction.
    /// </summary>
    internal (EducationalExecutionSnapshot Result, ComputeParameterRegistry ComputeParameters) ResetNeurons(
        ComputeParameterRegistry computeParameters,
        ValidatedExecutionConfiguration execution,
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256
    )
    {
        ArgumentNullException.ThrowIfNull(computeParameters);
        ArgumentNullException.ThrowIfNull(selectedCoordinates);
        ArgumentNullException.ThrowIfNull(actionIdentitySha256);
        lock (adoptionLock)
        {
            RequireNoResetInProgress();
            resetInProgress = true;
            try
            {
                ModelConfiguration model = configuration.ModelConfiguration;
                computeParameters.RequireBinding(model, currentSnapshot.Parameters, execution);
                NeuronResetMaterialProvider provider = new(
                    configuration,
                    currentSnapshot.InitializationRecord,
                    StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
                );
                EducationalTrainingSnapshot next = PrepareResetSnapshot(
                    currentSnapshot,
                    selectedCoordinates,
                    actionIdentitySha256,
                    policyIdentitySha256,
                    provider
                );
                return AdoptNativeCandidate(next, computeParameters, execution);
            }
            catch (OutOfMemoryException error)
            {
                throw new OptimizerException("Neuron-reset snapshot allocation failed before adoption.", error);
            }
            finally
            {
                resetInProgress = false;
            }
        }
    }

    private EducationalTrainingSnapshot PrepareResetSnapshot(
        EducationalTrainingSnapshot sourceSnapshot,
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256,
        INeuronResetMaterialProvider materialProvider
    )
    {
        OptimizerParameterSourceAdapter source = new(sourceSnapshot.Parameters);
        NeuronResetRequest request = new(
            source,
            sourceSnapshot.OptimizerState,
            new ResetConfigurationInput(
                NeuronResetMaterialContract.ConfigurationIdentity,
                configuration.ConfigurationSha256,
                ((IOptimizerParameterSource)source).GenerationId,
                ParameterSeedIdentity()
            ),
            new ResetActionInput(
                selectedCoordinates,
                actionIdentitySha256,
                policyIdentitySha256,
                NeuronResetMaterialContract.PrngSemanticsId
            ),
            new ResetLedgerInput(
                sourceSnapshot.GenerationLedgerPayload,
                sourceSnapshot.GenerationLedgerSha256,
                sourceSnapshot.GenerationLedger.InitializationEventIdentitySha256
            )
        );
        NeuronResetCandidate candidate = NeuronResetOperation.Apply(
            parameterPlan,
            optimizerConfiguration,
            configuration.ConfigurationSha256,
            request,
            materialProvider,
            new OptimizerParameterUpdateTransactionAdapter(sourceSnapshot.Parameters)
        );
        return EducationalTrainingSnapshot.CreateAuthenticated(
            parameterPlan,
            optimizerConfiguration,
            RequireRunnerRegistry(candidate.ParameterSource),
            candidate.OptimizerState,
            sourceSnapshot.InitializationRecord,
            configuration.ConfigurationSha256,
            candidate.GenerationLedger,
            candidate.GenerationLedgerPayload,
            candidate.GenerationLedgerSha256,
            candidate.ResetEvent,
            candidate.EventPayload,
            candidate.EventSha256
        );
    }

    private OptimizerStateBindings OptimizerBindings(ParameterRegistry parameters)
    {
        return new OptimizerStateBindings(
            parameterPlan,
            optimizerConfiguration,
            configuration.ConfigurationSha256,
            new OptimizerParameterSourceAdapter(parameters),
            ExecutionValueContract.GetId(configuration.ExecutionConfiguration.MasterDtype)
        );
    }

    private string ParameterSeedIdentity()
    {
        return currentSnapshot.InitializationRecord.ParameterSeed;
    }

    private void InvalidateActivationCaches()
    {
        currentSnapshot.Parameters.InvalidateActivationCaches();
    }

    private void RequireNoResetInProgress()
    {
        if (resetInProgress)
        {
            throw new OptimizerException("A reset callback cannot reenter training-state mutation.");
        }
    }

    private static ParameterRegistry RequireRunnerRegistry(IOptimizerParameterSource source)
    {
        return source is OptimizerParameterSourceAdapter adapter
            ? adapter.Registry
            : throw new OptimizerException("Runner parameter transaction returned an unsupported candidate source.");
    }
}
