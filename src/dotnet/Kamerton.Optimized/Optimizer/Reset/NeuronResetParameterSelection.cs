using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Optimized.Optimizer.Reset;

internal sealed partial class NeuronResetSelectionIndex
{
    internal readonly struct ParameterSelection : INeuronResetParameterBlockReplacer
    {
        private readonly int count;
        private readonly int first;
        private readonly SelectionGeometry geometry;
        private readonly AuthenticatedNeuronResetSlice[]? slices;
        private readonly ulong stride;

        private ParameterSelection(
            AuthenticatedNeuronResetSlice[] slices,
            int first,
            int count,
            SelectionGeometry geometry,
            ulong stride
        )
        {
            this.slices = slices;
            this.first = first;
            this.count = count;
            this.geometry = geometry;
            this.stride = stride;
        }

        internal static ParameterSelection Empty => default;

        internal bool HasSelection => count != 0;

        internal static ParameterSelection Create(
            AuthenticatedNeuronResetSlice[] slices,
            int first,
            int count,
            SelectionGeometry geometry,
            ulong stride
        )
        {
            return new ParameterSelection(slices, first, count, geometry, stride);
        }

        public void ApplyReplacements(ulong elementOffset, Span<float> block)
        {
            if (!HasSelection)
            {
                return;
            }

            if (geometry == SelectionGeometry.DownProjectionColumn)
            {
                ApplyColumns(elementOffset, block, clear: false);
                return;
            }

            ApplyRows(elementOffset, block, clear: false);
        }

        internal void ClearMomentValues(ulong elementOffset, Span<float> destination)
        {
            if (!HasSelection)
            {
                return;
            }

            if (geometry == SelectionGeometry.DownProjectionColumn)
            {
                ApplyColumns(elementOffset, destination, clear: true);
                return;
            }

            ApplyRows(elementOffset, destination, clear: true);
        }

        internal bool Overlaps(ulong elementOffset, int elementCount)
        {
            if (!HasSelection || elementCount == 0)
            {
                return false;
            }

            ulong end = checked(elementOffset + (ulong)elementCount);
            for (int selectionOffset = 0; selectionOffset < count; selectionOffset++)
            {
                AuthenticatedNeuronResetSlice slice = slices![first + selectionOffset];
                ulong intermediate = checked((ulong)slice.Selection.IntermediateIndex);
                if (geometry == SelectionGeometry.DownProjectionColumn)
                {
                    if (FirstColumnElement(elementOffset, intermediate) < end)
                    {
                        return true;
                    }
                }
                else
                {
                    ulong rowStart = checked(intermediate * stride);
                    ulong rowEnd = checked(rowStart + stride);
                    if (rowStart < end && elementOffset < rowEnd)
                    {
                        return true;
                    }
                }
            }

            return false;
        }

        private void ApplyRows(ulong elementOffset, Span<float> destination, bool clear)
        {
            ulong end = checked(elementOffset + (ulong)destination.Length);
            for (int selectionOffset = 0; selectionOffset < count; selectionOffset++)
            {
                AuthenticatedNeuronResetSlice slice = slices![first + selectionOffset];
                ulong rowStart = checked(checked((ulong)slice.Selection.IntermediateIndex) * stride);
                ulong rowEnd = checked(rowStart + stride);
                ulong overlapStart = Math.Max(elementOffset, rowStart);
                ulong overlapEnd = Math.Min(end, rowEnd);
                if (overlapStart >= overlapEnd)
                {
                    continue;
                }

                int destinationOffset = checked((int)(overlapStart - elementOffset));
                int sourceOffset = checked((int)(overlapStart - rowStart));
                int length = checked((int)(overlapEnd - overlapStart));
                Span<float> target = destination.Slice(destinationOffset, length);
                if (clear)
                {
                    target.Clear();
                }
                else
                {
                    GetRow(slice).Slice(sourceOffset, length).CopyTo(target);
                }
            }
        }

        private void ApplyColumns(ulong elementOffset, Span<float> destination, bool clear)
        {
            ulong end = checked(elementOffset + (ulong)destination.Length);
            for (int selectionOffset = 0; selectionOffset < count; selectionOffset++)
            {
                AuthenticatedNeuronResetSlice slice = slices![first + selectionOffset];
                ulong column = checked((ulong)slice.Selection.IntermediateIndex);
                for (
                    ulong elementNumber = FirstColumnElement(elementOffset, column);
                    elementNumber < end;
                    elementNumber = checked(elementNumber + stride)
                )
                {
                    int destinationOffset = checked((int)(elementNumber - elementOffset));
                    destination[destinationOffset] = clear
                        ? 0.0F
                        : slice.DownProjectionColumn[checked((int)(elementNumber / stride))];
                }
            }
        }

        private ulong FirstColumnElement(ulong elementOffset, ulong column)
        {
            ulong remainder = elementOffset % stride;
            ulong delta = column >= remainder ? column - remainder : stride - (remainder - column);
            return checked(elementOffset + delta);
        }

        private ReadOnlySpan<float> GetRow(AuthenticatedNeuronResetSlice slice)
        {
            return geometry switch
            {
                SelectionGeometry.UpProjectionRow => slice.UpProjectionRow,
                SelectionGeometry.GateProjectionRow => slice.GateProjectionRow,
                _ => throw new OptimizerException("Reset row geometry is outside the closed projection set."),
            };
        }
    }

    internal enum SelectionGeometry
    {
        UpProjectionRow,
        GateProjectionRow,
        DownProjectionColumn,
    }
}
