using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>Maps shared view-class registry failures onto the educational dtype boundary.</summary>
internal static class TensorViewClassAdmission
{
    internal static void RequireRegistered(TensorViewClass value)
    {
        try
        {
            _ = TensorViewClassContract.GetId(value);
        }
        catch (ArgumentOutOfRangeException error)
        {
            throw new DataTypeException(error.Message, error);
        }
    }
}
