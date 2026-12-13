# Kamerton benchmark terminal UI

A Textual client for the benchmark queue, live attempts, readiness observations and verified
measurement reports. It uses only the harness's JSON commands and JSONL event stream.

From the repository root:

```sh
./kamerton setup --family python
PYTHONPATH=tools/benchmark-tui/src .venv/bin/python -m kamerton_benchmark_tui
```

Use `--state-root build/benchmark/<name>` to select another queue, or `--actor <label>` to
override the OS username recorded with queue changes. The label is not authentication.
`--harness-command` overrides the harness executable; no shell is invoked.

Keys: `1` Queue, `2` Running, `3` Results, `4` Readiness; `a` preview and append a plan;
`d` remove a queued job; `s` request cancellation of an active attempt; `p` pause/resume
dispatch; `r` refresh; `w` reconnect an ended stream; `q` quit. Destructive actions ask first.
Queue changes use the displayed revision. A stale revision is reloaded, never retried for you.

Select a job in Results, then press `r`. Jobs are never combined implicitly. Qualification,
repeatability, precision and numerical-verification labels appear before timings. Unverified
bundles stay visible as errors. Unsupported report kinds are identified and remain available
through `report --job-id <id> --json`; the UI does not invent a substitute result.

Start benchmark execution using the existing CLI in another terminal. This UI does not launch
or own a runner. Pausing dispatch leaves the active measurement running; quitting disconnects
the viewer and joins its CLI children. No within-cell progress or ETA is available from the
current interface. If the stream ends, the displayed attempt state is the last observation.

Animations and periodic UI refresh are disabled, and queue reloads are coalesced. Refreshing
reports re-verifies evidence and can add CPU load, so it asks before refreshing during a known
active run. Measurement interference has not been qualified. During timing, run the viewer on
cores outside the measurement CPU set, for example with `taskset` on systems that support it.

The complete Textual dependency closure is hash-locked by project setup; no separate install
is needed. These are upstream dependencies, not bundled copies; exact licence evidence is in
`spec/dependency-obligations.json`.

Development checks are registered in `spec/quality-gates.json`. The tests include real current
CLI recordings, synthetic reports clearly labelled as fixtures, and headless Textual Pilot
scenarios. `scripts/record_fixtures.py` regenerates the corpus without executing a benchmark;
`scripts/export_screenshots.py` writes fixture screenshots below `build/tui-screenshots/`.
