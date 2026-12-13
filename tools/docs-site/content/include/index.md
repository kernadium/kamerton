:::guided
Think of a **neural network** as a big recipe of simple times and plus steps. Its adjustable numbers are called **weights**. They start as random noise. During **training**, the network nudges those weights until its guesses match real answers.

Kamerton builds the **exact same network** across **{{fact:engine_count}} engines** in **{{fact:family_count}} language families**. That gives **{{fact:route_count}}** named ways to run and benchmark them, plus **{{fact:forward_plan_count}}** speed timing plans. We compare results from the cases we check with one shared maths reference. A separate tool times benchmark runs.

Use the **Guided** and **Expert** switch in the top bar at any time. Both views are written to give the same facts and numbers, in different words.
:::

:::expert
Kamerton implements one deep residual SwiGLU multilayer perceptron (`GRAPH-001`) across
**{{fact:engine_count}} engines** in **{{fact:family_count}} language families** (**{{fact:route_count}}**
registered benchmark routes and **{{fact:forward_plan_count}}** forward-session timing plans).
For the cases we check, we compare results against a float64 canonical reference under
`NUMERICS-001`, `TOL-001` and `OPT-STATE-001`. One neutral external harness times benchmark
runs under `MEAS-001`. Read the educational scalar
implementations, inspect optimized CPU and GPU kernel routes, and keep implementation, test
execution, numerical qualification and publication eligibility strictly separate.
:::

[See the network](network-at-a-glance.html) · [All {{fact:engine_count}} engines](engines.html) ·
[Checks](verification.html) · [Word list](glossary.html)

Try our interactive tools. Test numbers with [number tests](lab-number.html), [random draws](lab-random.html), and [rounding bounds](lab-tolerance.html). Explore size and speed with the [model calculator](model-calculator.html), [trace player](lab-trace.html), [chip roofs](lab-hardware.html), [timing demo](lab-measurement.html), and [evidence map](lab-inventory.html).

## Language families and registered engines

{{fact:engine_family_summary}}

## One graph

:::guided
Every engine runs the same steps in the same order. First, it turns the raw input into a working list of numbers.

Next, that list passes through a stack of identical **residual blocks**. Each block evens out the numbers, runs a gated filter called **SwiGLU**, and adds a small update back onto the list.

At the end, the network evens out the list one more time and turns it into the final guess. Every run spells out all network sizes up front with no hidden defaults, and training and prediction keep separate, checked paths.
:::

:::expert
Input projection, pre-normalized residual blocks with RMSNorm and SwiGLU, final RMSNorm, and an
output projection (`GRAPH-001`). Configuration selects all dimensions explicitly with no silent
defaults; training and prediction keep separate, authenticated computation bases (`PROTOCOL-001`).
:::

## More than a successful build

Each engine has its own page with its status, folder path, routes, and timing plans. A passing CPU build does not prove a GPU path works, stores real BF16 bytes, runs on another box, or passes math checks. Unchecked cells stay **no evidence**, never a pass.

## Pick a path

| Learn | Inspect | Reproduce |
| --- | --- | --- |
| [Network and training](network-at-a-glance.html) | [Numerics and optimizer state](number-formats.html) | [Native commands](start.html) |
| [Optimizers](optimizers.html) | [Saved tuning and replay](replay.html) | [Learning checks](learning.html) |
| [Measurement scope](verification.html) | [Current engines](engines.html) | [Results and publication gaps](results.html) |

These local docs run offline with zero web requests. Building them does not publish a release or claim any speed ranking.
