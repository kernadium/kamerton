using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner.TrainStep;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.Train;

/// <summary>Closed finite train sequence admission; transport order is not execution order.</summary>
internal sealed class OptimizedTrainRequest
{
    private OptimizedTrainRequest(ConfigurationRecord configuration, TrainRequestContract requestContract)
    {
        Configuration = configuration;
        RequestContract = requestContract;
    }

    internal ConfigurationRecord Configuration { get; }
    internal TrainRequestContract RequestContract { get; }
    internal IReadOnlyList<TrainInputPair> Steps => RequestContract.Steps;

    internal static OptimizedTrainRequest Admit(
        EngineRequest request,
        Func<MaterializationLimit?>? queryLimit = null,
        TrainAdmissionMode mode = TrainAdmissionMode.OneShot
    )
    {
        ConfigurationRecord configuration = OptimizedTrainStepRequest.AdmitConfiguration(request, "train", queryLimit);
        TrainRequestContract admitted = TrainRequestContract.Admit(request, mode);
        return new OptimizedTrainRequest(configuration, admitted);
    }
}
