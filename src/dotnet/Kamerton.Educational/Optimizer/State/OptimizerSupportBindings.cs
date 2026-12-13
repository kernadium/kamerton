// Closes the family-shared Kamerton.OptimizerSupport types over this engine's types; every policy call
// lands in OptimizerStatePolicy.
global using FreezeSelection = Kamerton.OptimizerSupport.Step.FreezeSelection;
global using INeuronResetMaterialProvider = Kamerton.OptimizerSupport.Reset.INeuronResetMaterialProvider;
global using IOptimizerParameterSource = Kamerton.OptimizerSupport.IOptimizerParameterSource;
global using IOptimizerParameterUpdateTransaction = Kamerton.OptimizerSupport.IOptimizerParameterUpdateTransaction;
global using MaterialRequestAuthentication = Kamerton.OptimizerSupport.Reset.NeuronResetMaterialRequestAuthentication<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.OptimizerCohortLayout,
    Kamerton.OptimizerSupport.Resets.ResetMaterialRules<Kamerton.Educational.Optimizer.OptimizerCohortLayout>
>;
global using NeuronResetCandidate = Kamerton.OptimizerSupport.Reset.NeuronResetCandidate<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.OptimizerSupport.Resets.ResetRequest<Kamerton.Educational.Optimizer.State.OptimizerState>,
    Kamerton.Educational.Optimizer.OptimizerCohortLayout,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetGenerationLedger = Kamerton.OptimizerSupport.State.NeuronResetGenerationLedger<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetGenerationLedgerCodec = Kamerton.OptimizerSupport.State.NeuronResetGenerationLedgerCodec<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetOperation = Kamerton.OptimizerSupport.Reset.INeuronResetOperationPolicy<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.OptimizerSupport.Resets.ResetRequest<Kamerton.Educational.Optimizer.State.OptimizerState>,
    Kamerton.Educational.Optimizer.OptimizerCohortLayout,
    Kamerton.OptimizerSupport.Inventory.OptimizerParameterInventory,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using NeuronResetRequest = Kamerton.OptimizerSupport.Resets.ResetRequest<Kamerton.Educational.Optimizer.State.OptimizerState>;
global using OptimizerGradientInventory = Kamerton.OptimizerSupport.Inventory.OptimizerGradientInventory;
global using OptimizerParameterInventory = Kamerton.OptimizerSupport.Inventory.OptimizerParameterInventory;
global using OptimizerParameterSemantics = Kamerton.OptimizerSupport.Step.OptimizerParameterSemantics;
global using OptimizerStateAdmission = Kamerton.OptimizerSupport.State.OptimizerStateAdmission<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateAndLedger = Kamerton.OptimizerSupport.State.OptimizerStateAndLedger<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateBindings = Kamerton.OptimizerSupport.State.OptimizerStateBindings<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateCodec = Kamerton.OptimizerSupport.State.OptimizerStateCodec<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateRecordSources = Kamerton.OptimizerSupport.State.OptimizerStateRecordSources<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStepCandidate = Kamerton.OptimizerSupport.OptimizerStepCandidate<Kamerton.Educational.Optimizer.State.OptimizerState>;
global using OptimizerStepRequest = Kamerton.OptimizerSupport.OptimizerStepRequest<
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.OptimizerSupport.Step.FreezeSelection
>;
global using OptimizerWeightPosition = Kamerton.OptimizerSupport.Inventory.OptimizerWeightPosition;
global using ResetSliceAuthentication = Kamerton.OptimizerSupport.Reset.AuthenticatedNeuronResetSlice.Authentication<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.OptimizerCohortLayout,
    Kamerton.OptimizerSupport.Resets.ResetMaterialRules<Kamerton.Educational.Optimizer.OptimizerCohortLayout>
>;
global using UpdateCohortMap = Kamerton.OptimizerSupport.Inventory.UpdateCohortMap;
