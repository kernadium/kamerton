# The network and one training step

Kamerton uses one deep residual network shape. Sizes like width and block count are plain settings. Changing them never swaps in a different graph.

## A residual block

Each block evens out the running list with RMSNorm. Up and gate weights widen it to the inner width. The SwiGLU gate multiplies the up score by SiLU of the gate score. Down weights bring it back to model width, and the shortcut list adds back in.

At the end, a last RMSNorm and output layer make the final scores. Your setup picks whether to include an output bias. Starting weights and tensor names follow one shared rule across every engine.

## Training

1. Forward makes the guess and saves the backward scratchpad.
2. The chosen loss scores how far the guess missed the target.
3. Backward uses that scratchpad to find each weight and layer gradient.
4. The optimizer swaps in the new weights and matching state as one step.

An update finishes only when weights and optimizer state share the same version tag. Freezing and neuron resets act on exact neuron groups and keep every state rule intact.

## Prediction

Prediction runs forward with no saved scratchpad and no weight update.
Training speed and prediction speed are never mixed into one score.
See [measurement scope](verification.html) and [numerics](number-formats.html).
