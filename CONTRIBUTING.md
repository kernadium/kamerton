# Contributing to Kamerton

Pick one engine or tool to start with. For a bug report, include the engine, the command you ran, what you expected and what happened. A small reproducible example is more useful than a full training run.

## Tool prerequisites

Run commands from the repository root. Use `./kamerton list --json` to find your engine's ID. Install its native toolchain and the shared checking tools listed in the [installation guide](tools/docs-site/content/install.md). If you run checks against the reference answers, follow the [stored answers instructions](tools/docs-site/content/install.md#stored-answers). Do not generate replacement answers to make a test pass.

For example, to work on the educational Rust engine:

```sh
./kamerton doctor --engine rust_educational
./kamerton setup --engine rust_educational
./kamerton build --engine rust_educational
./kamerton test --engine rust_educational
```

`doctor` reports missing tools; it does not install them. `setup` downloads the locked dependencies. Build and test run offline. Use `--family rust` instead to work on the whole family. For a shared GPU, see [sharing a GPU during checks](tools/docs-site/content/verification.md#sharing-a-gpu-during-checks).

## Verify your change

Use descriptive names and test the behavior a caller observes. Preserve the specified rounding, update order and failure behavior. If a numerical test fails, investigate the difference rather than widening its tolerance.

Commit the change, then let the development build select its checks. Replace `origin/main` with the actual base of your branch and choose a fresh output directory:

```sh
./kamerton check --changed --comparison-ref origin/main --development-output build/development-check
```

The hosted pull-request workflow checks both Julia CPU routes (Julia Enzyme + OpenBLAS and Julia Reactant) with
`./kamerton check --engine julia --route cpu --no-gpu --comparison-ref BASE`, where `BASE` is the pull request's base commit. Julia's Reactant ROCm checks run on the
project machine.

If you change a block named in [copy checker exceptions](tools/quality/duplication-exceptions.md), run the copy check and ask the owning maintainer to remove the obsolete row or review its new fingerprint, package count and reason.

In your pull request, explain what changed, which checks ran and anything you could not verify. For a performance claim, give comparable before-and-after measurements on the same workload and device. A successful build alone is not a speed or accuracy result. See [verification and measurement scope](tools/docs-site/content/verification.md) and the [reader documentation](tools/docs-site/README.md).
