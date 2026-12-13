// Closes Kamerton.Diagnostics formula, request, reset-plan, and completed-reset types for the educational engine.
global using Kamerton.Diagnostics.Formulas;
global using CompletedResetQ8ReplayRequest = Kamerton.Diagnostics.CompletedReset.CompletedResetQ8ReplayRequest<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
global using CompletedResetValidationOperation = Kamerton.Diagnostics.CompletedResetPostconditions.CompletedResetValidationOperation;
global using CompletedResetValidationRequest = Kamerton.Diagnostics.CompletedReset.CompletedResetValidationRequest<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
global using DiagnosticResetPlanOperation = Kamerton.Diagnostics.DiagnosticResetPlanOperation;
global using DiagnosticResetPlanRequest = Kamerton.Diagnostics.DiagnosticResetPlanRequest;
global using ICompletedResetQ8Replay = Kamerton.Diagnostics.CompletedReset.ICompletedResetQ8Replay<Kamerton.Contracts.Configuration.ParameterShapeDescriptor>;
