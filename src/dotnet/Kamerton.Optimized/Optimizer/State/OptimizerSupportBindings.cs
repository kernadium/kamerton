// Closes the family-shared Kamerton.OptimizerSupport.State and Reset types over this engine's types; every policy call
// lands in OptimizerStatePolicy.
global using INeuronResetMaterialProvider = Kamerton.OptimizerSupport.Reset.INeuronResetMaterialProvider;
global using IOptimizerParameterSource = Kamerton.OptimizerSupport.IOptimizerParameterSource;
global using IOptimizerParameterUpdateTransaction = Kamerton.OptimizerSupport.IOptimizerParameterUpdateTransaction;
global using NeuronResetCandidate = Kamerton.OptimizerSupport.Reset.NeuronResetCandidate<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.Reset.NeuronResetRequest,
    Kamerton.Optimized.Optimizer.Cohort.OptimizerCohortLayout,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetGenerationLedger = Kamerton.OptimizerSupport.State.NeuronResetGenerationLedger<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetGenerationLedgerCodec = Kamerton.OptimizerSupport.State.NeuronResetGenerationLedgerCodec<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetOperation = Kamerton.OptimizerSupport.Reset.INeuronResetOperationPolicy<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePayload,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.Reset.NeuronResetRequest,
    Kamerton.Optimized.Optimizer.Cohort.OptimizerCohortLayout,
    Kamerton.OptimizerSupport.Inventory.OptimizerParameterInventory,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerParameterSemantics = Kamerton.OptimizerSupport.Step.OptimizerParameterSemantics;
global using OptimizerStateAndLedger = Kamerton.OptimizerSupport.State.OptimizerStateAndLedger<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateBindings = Kamerton.OptimizerSupport.State.OptimizerStateBindings<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePayload,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateCodec = Kamerton.OptimizerSupport.State.OptimizerStateCodec<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePayload,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateRecordSources = Kamerton.OptimizerSupport.State.OptimizerStateRecordSources<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePayload,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateResourceBudget = Kamerton.OptimizerSupport.State.OptimizerStateResourceBudget<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStepRequest = Kamerton.OptimizerSupport.OptimizerStepRequest<
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.FreezeSelection
>;
