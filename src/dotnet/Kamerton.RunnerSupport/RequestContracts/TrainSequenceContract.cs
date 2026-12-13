using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Current completed-step and publication snapshot checked by TrainSessionAllowance guards.</summary>
internal readonly record struct TrainSessionProgress(int CompletedSteps, bool Published);

/// <summary>Resolved train execution allowance and completion policy from one closed admission check.</summary>
internal sealed record TrainSessionAllowance(int WorkLimit, OrdinarySessionCompletionPolicy CompletionPolicy)
{
    internal bool IsCyclicSession => CompletionPolicy == OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit;

    internal TrainStepWitnessMode WitnessMode =>
        IsCyclicSession ? TrainStepWitnessMode.FinalStepOnly : TrainStepWitnessMode.AllSteps;

    internal static TrainSessionAllowance ExactPrefix(int stepCount)
    {
        return new TrainSessionAllowance(stepCount, OrdinarySessionCompletionPolicy.ExactDeclaredWork);
    }

    internal static TrainSessionAllowance ResolveSession(
        EngineRequest request,
        string requestPath,
        TrainRequestContract contract,
        int declaredWork
    )
    {
        TrainSessionAllowance allowance = contract.HasSequenceControl
            ? new TrainSessionAllowance(
                TrainSequenceContract.SessionWorkLimit(request, requestPath, contract.Steps.Count),
                OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit
            )
            : ExactPrefix(contract.Steps.Count);
        OrdinarySessionExecution.RequireAllowance(
            "train",
            declaredWork,
            allowance.WorkLimit,
            allowance.CompletionPolicy
        );
        return allowance;
    }

    internal void RequireCanRun(TrainSessionProgress progress, int workCount)
    {
        if (progress.Published || workCount < 1 || workCount > WorkLimit - progress.CompletedSteps)
        {
            throw new ArgumentException(
                IsCyclicSession
                    ? "Ordinary train work must fit the remaining authenticated cycle allowance."
                    : "Ordinary train work must fit the remaining exact input prefix."
            );
        }
    }

    internal void RequireCanPublish(TrainSessionProgress progress)
    {
        bool incomplete = IsCyclicSession ? progress.CompletedSteps == 0 : progress.CompletedSteps != WorkLimit;
        if (progress.Published || incomplete)
        {
            throw new ArgumentException(
                IsCyclicSession
                    ? "Ordinary cyclic train publication requires positive completed steps once."
                    : "Ordinary train publication requires its complete exact input prefix once."
            );
        }
    }
}

/// <summary>Backend-free admission of cyclic train session pair distinctness and authenticated step limit.</summary>
internal static class TrainSequenceContract
{
    internal const string ControlRole = "train_sequence_control";
    internal const string ControlSchema = "kamerton.train-sequence-control/v1";
    internal const int MaximumSessionSteps = ForwardSequenceContract.MaximumSessionWorkLimit;

    internal static void RequireDistinctPairs(IReadOnlyList<TrainInputPair> steps)
    {
        CyclicTrainPair[] pairs =
        [
            .. steps.Select(step => new CyclicTrainPair(Input: step.Input, Target: step.Target)),
        ];
        CyclicTrainProducerReport.RequireDistinctPairs(
            pairs,
            domainErrorMessage: "cyclic train pair count is outside its 1..2045 resource domain.",
            duplicateErrorMessage: "cyclic train requires distinct (input, target) artifact pair identities."
        );
    }

    internal static int SessionWorkLimit(EngineRequest request, string requestPath, int distinctPairs)
    {
        return ForwardSequenceContract.ReadBoundedControlCount(
            request,
            requestPath,
            new SequenceControlSpec(
                ControlRole: ControlRole,
                ControlSchema: ControlSchema,
                CountField: "step_count",
                MinimumCount: distinctPairs,
                MaximumCount: MaximumSessionSteps,
                InvalidControlMessage: "train session control requires its schema and integer K <= step_count <= 2147483647."
            )
        );
    }
}
