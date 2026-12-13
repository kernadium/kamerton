// Test-only global type aliases for Kamerton.Optimized.Tests.
global using Kamerton.Diagnostics.CompletedResetPostconditions;
global using Kamerton.Diagnostics.Formulas;
global using CompletedResetQ8ReplayRequest = Kamerton.Diagnostics.CompletedReset.CompletedResetQ8ReplayRequest<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
global using CompletedResetValidationRequest = Kamerton.Diagnostics.CompletedReset.CompletedResetValidationRequest<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
global using DiagnosticResetPlanOperation = Kamerton.Diagnostics.DiagnosticResetPlanOperation;
global using DiagnosticResetPlanRequest = Kamerton.Diagnostics.DiagnosticResetPlanRequest;
global using ICompletedResetQ8Replay = Kamerton.Diagnostics.CompletedReset.ICompletedResetQ8Replay<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
global using IDiagnosticResetPolicy = Kamerton.Diagnostics.IDiagnosticResetPolicy;
global using OptimizerStateRecords = Kamerton.OptimizerSupport.State.OptimizerStateRecords<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePayload,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;
global using ResetSliceAuthentication = Kamerton.OptimizerSupport.Reset.AuthenticatedNeuronResetSlice.Authentication<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.Cohort.OptimizerCohortLayout,
    Kamerton.OptimizerSupport.Resets.ResetMaterialRules<Kamerton.Optimized.Optimizer.Cohort.OptimizerCohortLayout>
>;
