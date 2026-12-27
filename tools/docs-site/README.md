# Local documentation

The public documentation address is [kamerton.kernadium.dev](https://kamerton.kernadium.dev/).

Build, compare or preview the documentation from the repository root:

```sh
PYTHONPATH=canonical-reference/src:tools/quality/src:tools/test-harness/src .venv/bin/python -m kamerton_quality.docs_site build
PYTHONPATH=canonical-reference/src:tools/quality/src:tools/test-harness/src .venv/bin/python -m kamerton_quality.docs_site check
PYTHONPATH=canonical-reference/src:tools/quality/src:tools/test-harness/src .venv/bin/python -m kamerton_quality.docs_site preview
```

The site lands in `build/docs-site`, outside Git. Open any page straight from disk, or serve the
folder over HTTP: the same files work both ways. `check` rebuilds in memory and compares bytes.
`preview` binds only `127.0.0.1:8765` (`--port` selects another local port) and adds the
bounded local reference queries; it never hosts, publishes or announces anything.

## GitHub Actions artifact and Pages

In Actions, run **Docs site** on the branch to check, leaving **Publish this release tag to
GitHub Pages** off. Download the `github-pages` artifact: its `artifact.tar` contains the
checked site, with `index.html` and `build-manifest.json` at its root. This works in a private
rehearsal without enabling Pages. Pushes and release events do not start this workflow.

Publication is a separate manual run on a `v*` release tag with the publish option enabled.
The repository must be public, Pages must be public and configured to use GitHub Actions,
and the `github-pages` environment must allow that tag. The workflow checks the repository
and Pages settings before starting the deployment job; it does not change either setting.

### Photographic Memory

The Learn page opens a standalone experiment. Normal builds show its three reference pictures
without fetching code or running an engine. To enable local training, build the optimized Rust
browser module with the commands in `tools/native-commands.md`, in a checkout whose browser
session accepts fresh input pixels on each step. Pass `--photo-engine-root <checkout>` to the
docs `build`, `check` or `preview` command. It reads the module and its client from that same
checkout; it never builds or downloads them. The output manifest records the SHA-256 of each.
Use HTTP for training; opening the file directly shows the reference comparison.

The preview gives the two workers separate response policies. On a static host, set
`Content-Security-Policy: default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'none'`
on `assets/photographic-memory/worker.mjs` and
`Content-Security-Policy: default-src 'none'; script-src 'self'; connect-src 'self'` on
`assets/photographic-memory/engine-loader.mjs`. Only the loader needs a connection, to read the
module from the same origin. The HTML page's policy does not set a worker's network permissions.

## What the build needs

`./kamerton setup` (or the quality bootstrap) installs the pinned Node packages of
`requirements/docs-site/` once, in the shared tools place, with `npm ci --ignore-scripts
--no-audit --no-fund --no-update-notifier`; the build only reads them, offline. They are Shiki
(code highlighting), Temml (formulas), D3 (figures), Anime.js (the films) and the Inter and
JetBrains Mono fonts. None of them sends telemetry: none has a telemetry service, their shipped
code was searched for network calls, the install ran with networking switched off (`unshare
-rn`, from the npm cache), and the build never starts a network request. A missing Node, package,
data file, setting or quoted source file stops the build with a message; there is no fallback.

## How a page is made

- **Pages** are HTML fragments in `content/pages/` (a `<!-- page: {...} -->` header, then the
  body, held to a closed tag and attribute vocabulary) or Markdown in `content/`. Markdown in
  `content/include/` is merged into a fragment with `<!-- include:name -->`.
- **Order:** the one table of contents is `docs_site/navigation.py`; a page without a place, or
  a place without a page, stops the build.
- **Numbers:** every number is a token, `{{fact:key}}` or `{{fact:key|format}}`, filled from the
  repository's settings and recorded runs (`docs_site/facts/fact_sets.py`). The film story's values
  come from `data/reference-examples.json`, which `make -C canonical-reference
  docs-examples-write` records from the reference implementation and `docs-examples-check`
  recomputes. Teaching constants that no setting holds live, with their sources, in
  `data/teaching-constants.json`. The tests scan every page for typed numbers.
- **Code** shown on a page is quoted from the repository at build time: a `data-file` block names
  the file, a line that must occur exactly once in it and a line count, so moved code stops the
  build. Code and formulas are rendered at build time by `build-tools/render.mjs`.
- **Scripts** are written as ES modules in `assets/` and bundled at build time into classic
  scripts named by checksum: one shell script for every page and one script per set of figures.
  Data is written as classic data scripts. The output has no module script and no `fetch`.

## Checking in a browser

```sh
node tools/docs-site/build-tools/smoke.mjs build/docs-site file
node tools/docs-site/build-tools/smoke.mjs build/docs-site http
node tools/docs-site/build-tools/scroll-check.mjs build/docs-site [--shots <folder>]
```

The smoke test opens every page from disk or over a local server in headless Chromium (no
background networking, sync or component updates) and checks for script errors, the sidebar,
the reading level before first paint and across pages, keyboard search, every figure and every
lab.

The scroll check scrolls every page from top to bottom at 1440, 1024, 768, 390 and 360 px wide, in
both themes, and fails when a sticky or fixed element other than the site header lies over a
table, figure, drawing, heading, code block, paragraph or calculator card at any step. The
calculator's summary bar is checked by its own rules: it shows only while the readouts are
scrolled away, inside the calculator's column, and leaves before the calculator ends. With
`--shots`, it saves the window at every step of the calculator page for review.

The build manifest binds the input files and the builder's sources. The documentation itself
is not numerical or hardware qualification.

## Preview results

Share only exported public result rows produced by `./kamerton bench export-public-result`; never
share internal result bundles (`raw.json`, `report.json`, `binding.json`) or `routes-summary.json`,
which retain local host paths and device bindings for local replay. Export one content-addressed
row outside the repository checkout from a verified bundle (or an explicit `--no-bundle-reason`
when a point did not run); the bundle's recorded source revision (or exporting checkout `HEAD`
for `--no-bundle-reason`), commit root Git tree ID (`source_tree`), and `VERSION` are verified
automatically. Runs that failed benchmark checks refuse numeric export by default; pass
`--allow-failed-checks` with `--bundle` to publish a number-free failed-checks row carrying a
closed reason code:

```sh
./kamerton bench export-public-result --route ROUTE --profile PROFILE \
  --bundle RESULT_BUNDLE --output-directory /path/to/kamerton-results/results \
  --machine-class laptop --power-mode balanced \
  --runtime-not-applicable --known-defects-reviewed --json
```

Without a checkout the site shows no results. For an offline rehearsal include
`canonical-reference/src` on `PYTHONPATH` and supply both
`--results-root /path/to/local/results-checkout` and `--results-revision FULL_COMMIT` to
`build` or `check`. The build never fetches. It reads the pinned Git blobs, not the worktree.
An empty results commit shows no numbers; an unavailable checkout, missing revision, or invalid
file stops the build. Run files are canonical public result JSON in
`results/<sha256-of-file-bytes>.json`.
Partial rehearsals mark absent points separately from an explicit “Did not run” entry.
`--require-complete-results` checks the full planned roster. `--require-release-metadata`
also requires reviewed reproduction metadata (including the commit root Git tree ID) for every
measured row, matched against `--public-source-revision FULL_COMMIT` by commit or root Git tree ID.
The source commit must be available locally. A time faster than the chip's physical limit prints as
a measurement error in row details only and is never ranked; a measured reference beaten by two or
more engines is labelled on the reference and its percentages while engines keep their times and
places; and failed output checks or declared-repeatable start mismatches hold `--require-release-metadata`
builds until resolved. None of these flags authorizes publication.

Use the same arguments with `results-readme` instead of `build` to render the results
repository's front-page Markdown to standard output. It shows the same preview table and links
to the files in its own revision; the docs site links to the exact pinned results commit.
