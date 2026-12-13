// Test-only global type aliases for Kamerton.Educational.Tests.
global using CompletedResetSnapshotAuthentication = Kamerton.Diagnostics.CompletedResetPostconditions.CompletedResetSnapshotAuthentication;
global using CompletedResetValidationContext = Kamerton.Diagnostics.CompletedReset.CompletedResetValidationContext<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
global using ConfigurationException = Kamerton.Contracts.Configuration.ConfigurationException;
global using DiagnosticFormulaRequest = Kamerton.Diagnostics.DiagnosticFormulaRequest;
global using IDiagnosticResetPolicy = Kamerton.Diagnostics.IDiagnosticResetPolicy;
global using OptimizerArtifactPublication = Kamerton.RunnerSupport.Publication.OptimizerArtifactPublication;
global using OptimizerStateCodecContext = Kamerton.OptimizerSupport.State.OptimizerStateCodecContext<Kamerton.Contracts.Configuration.ParameterShapePlan>;
global using OptimizerStateRecordAdmission = Kamerton.OptimizerSupport.State.OptimizerStateRecordAdmission<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateRecordLayout = Kamerton.OptimizerSupport.State.OptimizerStateRecordLayout<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateRecords = Kamerton.OptimizerSupport.State.OptimizerStateRecords<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStateResourceBudget = Kamerton.OptimizerSupport.State.OptimizerStateResourceBudget<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using OptimizerStreamingAuthentication = Kamerton.OptimizerSupport.State.OptimizerStateStreamingAuthentication<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Contracts.Configuration.ParameterShapeDescriptor,
    Kamerton.Educational.Optimizer.State.OptimizerStatePayload,
    Kamerton.Educational.Optimizer.State.OptimizerState,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using ResetLedgerStreamingCodec = Kamerton.OptimizerSupport.State.NeuronResetGenerationLedgerStreamingCodec<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Educational.Optimizer.State.OptimizerStatePolicy
>;
global using TrainSequenceContract = Kamerton.RunnerSupport.RequestContracts.TrainSequenceContract;
