{"title":"Neuron reset","summary":"Give chosen hidden neurons fresh weights and fresh optimizer state, specified to the bit."}
---
# Neuron reset

During training some hidden neurons can stop contributing: their gate stays closed or their
output barely changes, so they no longer learn. A neuron reset gives such neurons a fresh start.

## What one reset does

In each block, hidden neuron `i` owns three slices of weights: row `i` of the up projection,
row `i` of the gate projection and column `i` of the down projection. A reset of that neuron:

1. draws new values for all three slices from the same normal distribution, with the same
   per-matrix scale, as initialization, but from a random stream reserved for resets;
2. sets the optimizer state of those slices to zero: both AdamW moments, or the Muon momentum;
3. with AdamW, restarts the bias correction for that neuron, as if it had never been updated.

Other neurons' weights stay bit-for-bit unchanged, and so does the optimizer's step count. With
32-bit AdamW and with Muon, other neurons' optimizer state is unchanged too. With 8-bit AdamW,
moments are stored in blocks of 256 values that share one scale, so a block that holds part of a
reset slice is encoded again once, with the block's new scale: the stored codes of other values in
that block, and the values they decode to, can change. A reset is all or nothing: if any part
fails, nothing changes.

The reset is specified to the bit, so every engine must produce the same bits for the same
request. Each neuron counts its own resets, and that count is part of where its new random values
come from, so resetting a neuron twice gives two different draws, and both are reproducible.
Scenarios 2a, 2b and 3 of the reference check include one reset. Those training scenarios are not
claimed as verified for any engine (see [what is verified](limitations.html)).

## Who decides which neurons

You do. A reset is an explicit `reset-neurons` request that names the neurons by block and
index. The project never resets a neuron on its own: no score or threshold triggers it, and it
never happens inside a timed range.

## Related methods

Resetting under-used neurons is not new. Two published methods are closest:

- **Neural Rejuvenation** (Siyuan Qiao, Zhe Lin, Jianming Zhang and Alan Yuille, CVPR 2019,
  doi:10.1109/CVPR.2019.00015; arXiv:1812.00481) detects dead neurons during training, measures how much of the network is
  in use, and brings dead neurons back by reallocating and reinitializing them, then trains them
  with dedicated training schemes.
- **ReDo** (Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro and Utku Evci, "The Dormant Neuron
  Phenomenon in Deep Reinforcement Learning", ICML 2023; arXiv:2302.12902) scores each neuron
  by its average activation relative to its layer, calls it dormant at or below a threshold, and
  recycles it: new incoming weights from the original initialization distribution, and outgoing
  weights set to zero.

How ours differs:

- **Selection is yours, not a rule's.** Both methods decide by themselves which neurons to reset.
  Kamerton provides the reset operation only; choosing neurons is left to the caller, so any
  selection rule can be tried on top of it.
- **The outgoing weights are drawn afresh, not zeroed.** ReDo sets them to zero; here the
  neuron's column of the down projection is drawn again like its incoming rows.
- **The optimizer state is part of the reset.** The neuron's moments are zeroed and, with AdamW,
  its bias correction restarts. The ReDo paper does not describe what happens to the optimizer
  state.
- **It is exact.** Both methods describe a training technique. Here the reset is a numerical
  contract: new weights, zeroed state and restarted bias correction are specified to the bit,
  and the reference check compares each engine's reset against them.
