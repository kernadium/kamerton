using System.Diagnostics;
using Kamerton.Educational.Optimizer.AdamW;

namespace Kamerton.Educational.Optimizer.Parameter;

/// <summary>
/// One named before/after pair while streaming, with no heap object or hidden mutable training state.
/// </summary>
[DebuggerDisplay(
    "{Position.Tensor.CanonicalName,nq}[{Position.ElementNumber}] neuron {Position.Neuron}: {Before} -> {After}"
)]
internal readonly record struct OptimizerWeightUpdate(
    OptimizerWeightPosition Position,
    AdamWElement Before,
    AdamWElementUpdate After
);
