{"title":"Current engines","summary":"All registered engines, code locations, implementation lineage, declared routes and benchmark plans generated from repository settings."}
---
# Current engines

:::guided
Picture asking **{{fact:engine_count}}** musicians in **{{fact:family_count}}** instrument groups to play the exact same sheet music. Here, every engine builds the **exact same neural network** in a different coding language or tool. That lets us check accuracy and speed fairly.

This page reads all settings straight from the code tree. It lists **{{fact:engine_count}} engines**, **{{fact:declared_route_count}}** declared ways to run them across CPU and GPU (**{{fact:route_count}}** of which are named benchmark routes), and **{{fact:forward_plan_count}}** forward speed timing plans.
:::

:::expert
This build generates its engine roster, code roots, lineage map, declared routes and benchmark
plans directly from `spec/engines.json`, `spec/quality-gates.json`, `spec/*-package-layout.json`,
`benchmarks/route-names.json`, `benchmarks/benchmark-definition.json`, `benchmarks/plans/*.json`,
`benchmarks/tuning-choice-roots.json` and `tools/docs-site/data/engine-lineage.json`:
**{{fact:engine_count}} engines** across **{{fact:family_count}} language families**,
**{{fact:declared_route_count}} declared routes** (**{{fact:route_count}}** registered benchmark route names)
and **{{fact:forward_plan_count}} forward-session timing plans**.
:::

## Engine lineage

{{fact:engine_lineage_section}}

## Code locations and declared routes

{{fact:engine_code_table}}

## Benchmark plans and network profiles

{{fact:engine_benchmark_section}}

## Inspecting and running engines locally

From the repo root, `./kamerton list --json` prints all engine names, folder paths, and build or test commands. Swap `--engine` for any name from the table above, or use `--family` for one language group. Run `doctor` and `setup` first, then build or test. See `CONTRIBUTING.md` and [install the tools](install.html) for setup details.

One engine counts once even when it runs on both CPU and GPU. These tables are **not** a speed race or proof of full checks. A passing build never proves an engine ran on another chip or passed every math check. No unverified timings, source line counts, or scores from other boxes rank these engines.
