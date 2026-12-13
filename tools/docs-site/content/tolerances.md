{"title":"Tolerances: when do two engines agree?","summary":"How an engine's outputs are judged against the reference implementation, why limits are calibrated in advance from legal rounding orders, and live comparison counts."}
---
# Tolerances: when do two engines agree?

Numerical conformance catches implementation mistakes; it never ranks engines by accuracy. Every
limit is fixed in advance under `spec/decisions/TOL-001.json` and recorded in
`spec/assets/tolerance/calibration.json`. No engine's output, and no distance between engines, ever
sets or widens a limit.

## Exact equality versus floating-point bounds

Some outputs have zero numeric slack:

- **Exact equality required:** tensor shapes, data types, names, layouts, contract versions,
  digests, Philox4x32-10 random words, 8-bit optimizer codec known-answer outputs, structural
  counts, events, generations, and cohort age products must match exactly.
- **Exact-zero tensor preservation:** an all-zero required canonical reference tensor requires an
  exact-zero candidate tensor; no nonzero floor excuses a nonzero output on an all-zero tensor.
- **Non-finite refusal:** every stored reference value is finite. Any `NaN` or infinite value from
  an engine fails immediately before any distance or ULP calculation runs.
- **Signed zero:** `+0` and `-0` have numeric distance zero under IEEE equality while retaining a
  sign-mismatch diagnostic count and first logical index.
- **Subnormal flush-to-zero rule:** producing exact zero for a nonzero subnormal reference value
  (`0 < |h_i| < 2^{{fact:tol.subnormal_bound_exponent}}`) passes only on routes that explicitly
  declare subnormal flush-to-zero (`FTZ`) and fails on every other route.

Floating-point outputs can legitimately differ in their lowest bits when legal implementations sum
products in a different order or fuse multiply-adds. `TOL-001` derives per-tensor bounds ahead of
time from {{fact:tol.legal_variant_count|count_word}} preregistered legal FP32 execution variants
against an independent high-precision reference center `H1` (cross-checked by an independent high-precision baseline `H2` within
`RMS(H1 - H2) <= {{fact:tol.baseline_agreement_relative}} * RMS(H1)`):

- **Variant `A`:** ascending separate FP32 products and adds for matrix products and RMS
  normalization arithmetic.
- **Variant `P`:** adjacent pairwise reduction of the same separately rounded FP32 products.
- **Variant `F`:** ascending exact FP32 fused multiply-accumulate (`FMA`) for matrix products, with
  RMS normalization kept on non-FMA arithmetic.

## Metric, margin, floors, and discrete gates

For each calibrated tensor role, acceptance requires **both** the normwise predicate and the
conjunctive per-element predicate:

- **Normwise limit (`RMS(X - H) <= L`):** absolute RMS error (`sqrt(sum((x_i - h_i)^2) / n)`),
  with `L = max({{fact:tol.margin_factor}} * d, F_dtype)` carrying a
  {{fact:tol.margin_fraction|pct}} margin over the maximum preregistered legal-variant RMS distance
  `d` to the center `H1`, bounded below by the actual-storage relative floors `F_dtype`
  (`{{fact:tol.fp32_relative_floor}} * RMS(H)` for FP32 storage and
  `{{fact:tol.bf16_relative_floor}} * RMS(H)` for BF16 storage).
- **Conjunctive per-element limit (`max_i |x_i - h_i| <= L_inf`):** every element must also satisfy
  `L_inf = max({{fact:tol.elementwise_margin_factor}} * E_inf, elem_floor)`, where `E_inf` is the
  maximum per-element distance across the legal variants `{A, P, F}` and `elem_floor` is
  `{{fact:tol.fp32_elementwise_floor}} * max|H|` for FP32 storage or
  `{{fact:tol.bf16_elementwise_ulp_factor}} * ULP_bf16(max|H|)` for BF16 storage.
- **BF16 discrete gates:** BF16-stored roles retain discrete code-distance and permitted mismatch
  count gates derived from the legal variants alongside the normwise and per-element limits.
- **Below-head weight-gradient rows:** weight gradients below the output layer carry an additional
  per-row predicate on top of the whole-matrix predicate so a localized row bug cannot hide inside
  a large matrix norm.
- **8-bit training optimizer state:** fixed codec tests require bit-exact codes and scales, while
  multi-step training decodes each stored `(code, scale)` pair through the authenticated codec and
  judges logical moments against propagated numeric floors (retaining code distance as a
  diagnostic).

## Wrong-answer control screen

A tolerance bound counts as active only when it proves it can catch a deliberately wrong answer
(`control_screen_met=true` in `spec/assets/tolerance/calibration.json`). Whenever a derived bound
fails to reject its adversarial wrong-answer control, that comparison stays **not checked** rather
than passing silently. Every role passes independently: no global summary, FP32 mode result, or
other phase rescues a failing or unchecked role.

## Current calibration inventory

Formula constants above and counts and rows below are generated directly from
`spec/decisions/TOL-001.json` and `spec/assets/tolerance/calibration.json`:

{{fact:calibration_scenario_table}}

- **BF16-mode calibrated comparisons:** `{{fact:calibration_total}}` total —
  `{{fact:calibration_met}}` checked (`{{fact:calibration_met_bf16}}` BF16-stored and
  `{{fact:calibration_met_fp32}}` FP32-stored) and `{{fact:calibration_not_met}}` not checked.
- **FP32-mode diagnostic comparisons:** `{{fact:fp32_not_checked_count}}` master-parameter
  comparisons are reported not checked because their wrong-answer controls are not met.

## Related pages

- [Tolerance lab](lab-tolerance.html) lets you explore illustrative rounding bands and stored
  distances interactively.
- [What is verified, and known limits](limitations.html) lists per-scenario claim conditions and
  known numerical limits.
- [Verification and measurement scope](verification.html) explains the wrong-answer census and
  evidence boundaries.
- [Decisions (`TOL-001`)](decisions.html#tol-001) and
  [Decisions (`NUMERICS-001`)](decisions.html#numerics-001) summarize the governing rule files.
