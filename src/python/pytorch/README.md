# Native PyTorch comparison anchor

This package answers a comparison question: what does ordinary PyTorch produce on the same graph, weights and inputs? It is not a ranked engine. It uses PyTorch's linear layers, RMS normalization and SiLU rather than custom kernels or a recreation of another engine's rounding rules.

With the package, its shared dependencies and the selected PyTorch runtime available, run an ordinary forward request:

```sh
python -m kamerton_pytorch forward --request request.json --report out/report.json
```

The request identifies the model, parameter and input TensorPacks, device, precision and output directory. In this example, the request declares `out` as its output directory. A successful call writes the output TensorPack and a report with its size and digest.

To create those starting weights, use `init --request request.json --report out/report.json` with a seed and no workload. A graph-only request writes two files: the FP32 weights and a record tying them to the seed. If the request also specifies AdamW32, it writes three more: the fresh optimizer tensors, their descriptor and an empty reset ledger. These describe step zero, not a checkpoint after training.

- **CPU or ROCm GPU:** use the matching PyTorch runtime. The anchor does not replace an unavailable GPU with a CPU.
- **FP32 or BF16:** master weights are FP32 in both modes. In BF16 mode, PyTorch autocast selects the precision of eligible operations; it does not convert every intermediate to BF16.
- **Repeated inference:** a protocol client can open `forward --session --report out/report.json`, load once and issue multiple runs against resident weights and inputs. This mode uses framed messages, not shell commands on standard input.
- **Repeated training:** a protocol client can open `train --session --report out/report.json` from the source checkout. Successive runs in that session keep the same weights and AdamW optimizer state. On the GPU, each run waits for its work to finish before acknowledging it. Finishing the session exports weights, not a resumable optimizer checkpoint.
- **Training:** use `train --request request.json --report out/report.json` with fresh AdamW32 state, all cohorts active, and mean squared error or softmax cross entropy. The comparison request declares just one output: `next_parameters` (an FP32 TensorPack usable for inference). The report records loss and step evidence. No optimizer checkpoint is exported: these weights cannot resume the same AdamW run. A standard four-output training request, reset history, and 8-bit AdamW are not supported.
