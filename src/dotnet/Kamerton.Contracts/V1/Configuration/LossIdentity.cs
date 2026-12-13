namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Closed loss identities admitted by the version-1 graph contract.</summary>
public enum LossIdentity
{
    /// <summary>Mean squared error over prediction and target tensors.</summary>
    MeanSquaredError,

    /// <summary>Softmax cross entropy over logits and class indices.</summary>
    SoftmaxCrossEntropy,
}

/// <summary>Maps loss variants to their exact protected identifiers.</summary>
public static class LossIdentityContract
{
    /// <summary>Returns the protected identifier for a registered loss identity.</summary>
    public static string GetId(LossIdentity lossIdentity)
    {
        return lossIdentity switch
        {
            LossIdentity.MeanSquaredError => "mean_squared_error",
            LossIdentity.SoftmaxCrossEntropy => "softmax_cross_entropy",
            _ => throw new ModelConfigurationException(
                "lossIdentity is outside the closed GRAPH-001 loss registry.",
                nameof(lossIdentity)
            ),
        };
    }
}
