"""Terminal front end for the benchmark harness: a separate client of its machine interface.

`machine_interface` reads the harness's versioned `--json` envelopes and `watch --jsonl`
stream; `presentation` turns them into display rows. Neither imports a UI framework, so the
framework choice stays open: only `textual_frontend` depends on Textual.
"""
