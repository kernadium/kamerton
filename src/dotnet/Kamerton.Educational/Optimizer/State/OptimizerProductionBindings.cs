global using AdmittedStep = Kamerton.OptimizerSupport.Step.AdmittedStep<
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateStreamingCodec = Kamerton.OptimizerSupport.State.OptimizerStateStreamingCodec<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStepCompletion = Kamerton.OptimizerSupport.Step.OptimizerStepCompletion<
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
