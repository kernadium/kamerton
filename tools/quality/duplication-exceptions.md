# Copy checker exceptions

This file records the approved permanent exceptions for the duplicate-code check.
Each exception identifies the duplicated text and the maximum number of copies allowed
in each named package. If you change a listed block, check its partner and ask the
owning maintainer to remove the obsolete row or review its new fingerprint, package
count and reason. The whole-tree check before the push (`--pre-push`, which
`make release-quality` runs) fails if a copy lacks an approved exception, if a copy is
recorded only as temporary debt, or if a recorded fingerprint no longer appears in the
whole-tree scan.

## Review and exception process

Same-language engine/engine and engine/shared copies are addressed first. Merge the
same approach into family packages before tuning it; retain only the genuinely
different parts of different approaches. Copies inside one engine follow. A group
reason covers only the paths and symbols explicitly named for it. Being test code or
lacking time is not a reason to keep a copy.

For a new finding, supply its exact paths and symbols, the reason, and the proposed
fix to the owning maintainers. Only the maintainers can add a new permanent
exception row. A merge must leave affected results bit-for-bit identical, or explain a
difference before it lands. If one engine's computation was copied from another
framework's engine, its purpose and independence claims require a decision by the
maintainers; this document grants no independence exception.

Demonstrated checker noise is fixed in the checker through ordinary review, not by
loosening thresholds, filters or matching. Import statements are such noise: they
carry no logic, so the gate does not report a clone of import statements unless at
least 75 tokens of other code were copied with them. The checker's import-block module
lists each language's import statements. The four C++ copy-check rules are written
verbatim in `numeric_tables.py` (numeric-literal data tables),
`duplication_filters.py` (the C++ jscpd code-token floor),
`cpp_declaration_surface.py` (declaration surface) and `duplication.py` (exclusion of
the C++ source audit's negative-control fixtures). Mechanical-change findings are not
automatically exempted. Any requested weakening requires a decision by the maintainers.
There is no CLI waiver. Apart from a matching row of the table below, nothing added
here can make a failing scan pass.

Scanner/tool/Git/resource errors remain failures. A language with `no_inputs` has no
measurement, not a passing scan. Resolve the reported prerequisite and rerun the same
command with the reviewed explicit comparison reference.

## Recorded permanent exceptions

A row here is a permanent exception: the gate reports a finding that matches it as a
recorded exception instead of a failure. Only the maintainers can add a row, through
the process above. A row stays while its copies exist in the whole-tree scan and must
leave when they are gone. A row matches a finding by its duplicated text and the
packages that hold it, never by file path:

- **Language**: the scanned language: `python`, `cs`, `rust`, `cpp`, `julia`
  or `mojo`.
- **Duplicated text**: the finding's full fingerprint, in backticks: the SHA-256 of the
  language and the duplicated source lines. Editing those lines gives a new
  fingerprint, so the row no longer matches.
- **Packages**: the package of each listed copy, once per copy, in backticks and
  separated by commas. A package is the folder directly under its source root:
  `canonical-reference`, `tests/conformance`, `tools/<tool>` or
  `src/<language>/<package>`. Moving files within their packages keeps the match; a
  copy in another package, or an extra copy in the same package, is reported again.
- **Reason**: the case, file, partner, and why the copy is kept instead of merged.

In ordinary changed-line comparisons, the report lists every row that matched no
finding (`DUPLICATION_UNMATCHED_EXCEPTION`) and marks it "copies present" or
"copies gone". In `--pre-push`, every copy in the whole-tree scan must match a row
here, and every recorded row whose copies are gone fails the check.

| Language | Duplicated text | Packages | Reason |
| --- | --- | --- | --- |
| cs | `03fec6ba489b646a081520bf6e6dee0cad8b84d9ce948a20708d84c0f680befa` | `src/dotnet/Kamerton.Educational` | In `EducationalExecution.Initialization.cs`, paired with `OptimizedExecution.Initialization.cs`: fixed-order training setup passes the Educational engine's parameter, state and artifact values to shared codecs. The order is visible beside the engine's bindings; the codecs are not repeated. |
| cs | `3d4f175f0e76b907cc9d8822683fc55dfab456ccd3982b6cd57f93ba0bb17ada` | `src/dotnet/Kamerton.Optimized` | In `OptimizedExecution.Initialization.cs`, paired with `EducationalExecution.Initialization.cs`: fixed-order training setup passes the Optimized engine's parameter, state and artifact values to shared codecs. The order is visible beside the engine's bindings; the codecs are not repeated. |
| cs | `c1b9d4a8aa7b5b444435ecfef45c63d52a9a620b9a2c7305314258af359f217d` | `src/dotnet/Kamerton.Educational.Tests` | Stream copy helper and start of its bounded source in `EducationalExecutionPublicConsumer.cs`, paired with `OptimizedExecutionPublicConsumer.cs`. Each native public-API consumer compiles alone as one file; a shared source defeats that proof and a new public export exceeds the tested API. |
| cs | `c38ec6a41232c2911e426b39cab7051223a1f21d4454bbe9c82a4ac10d5ac9a5` | `src/dotnet/Kamerton.Optimized.Tests` | Stream copy helper and start of its bounded source in `OptimizedExecutionPublicConsumer.cs`, paired with `EducationalExecutionPublicConsumer.cs`. Each native public-API consumer compiles alone as one file; a shared source defeats that proof and a new public export exceeds the tested API. |
| cs | `36f44bf3729f9fadc010b95fa3a0d8184ff9eb4abf3dd0c16d13660bfda06863` | `src/dotnet/Kamerton.Educational` | Educational `Runner/PrngSelftestExecution.cs`, paired with Optimized's file of the same name: binds engine-owned provider admission and random-number calls to shared self-test encoding. The lower-layer random-number library cannot see self-test record types. |
| cs | `72f76a2f8dcd7c1c8944f0944403275cf8a123109c9c238a31eff32d8f7ec5b7` | `src/dotnet/Kamerton.Optimized` | Optimized `Runner/PrngSelftestExecution.cs`, paired with Educational's file of the same name: binds engine-owned provider admission and random-number calls to shared self-test encoding. The lower-layer random-number library cannot see self-test record types. |
| rust | `49d0883c208291235cec322f4b43a9d9df249ef3a1c93edc2907c229534aaeed` | `src/rust/educational` | Educational `engine/gradient_registry.rs`, paired with CubeCL `engine/graph/gradient_registry.rs`: exposes its own entries, size, emptiness and exact-name lookup. A common implementation would couple the engines or introduce a generic registry and entry-name interface for these four small operations. |
| rust | `dae56ba0fcb18f45a62658b1b879dfec15f71dbe4ea0c1c97cba2bfdd445150c` | `src/rust/cubecl` | CubeCL `engine/graph/gradient_registry.rs`, paired with Educational `engine/gradient_registry.rs`: exposes its own entries, size, emptiness and exact-name lookup. A common implementation would couple the engines or introduce a generic registry and entry-name interface for these four small operations. |
| python | `3c76b8b3f6ea9de492ba4b7e033a299321d03d899d3eefd4856050b3188a78ce` | `src/python/jax` | JAX `optimizer/program_ports.py`, paired with Triton's file of the same name: concrete engine dataclasses and shared boundary bindings supply native types, error and authentication callback to shared validation. A parameterized generic alias alone does not provide a distinct runtime class. |
| python | `ab45e7462d7271184573f6a6d0d8cdbb505b20613c824e4dd8bdd7b31afdf52f` | `src/python/triton` | Triton `optimizer/program_ports.py`, paired with JAX's file of the same name: concrete engine dataclasses and shared boundary bindings supply native types, error and authentication callback to shared validation. A parameterized generic alias alone does not provide a distinct runtime class. |
| python | `262b559242e423f32938e03ea56dccb45095d3fd3fe8975bf44ae2744dab0631` | `src/python/jax` | JAX `optimizer/reset_program_ports.py`, paired with Triton's file of the same name: real native request classes and shared boundary bindings supply the exact view and output types to shared validation. Both checkers report this block; this jscpd span is one line longer than the CPD span. |
| python | `dc741638b816cd8394f4e4c60056f4eeb06d8741df89a5fe615e8ba8cf42f23d` | `src/python/jax` | JAX `optimizer/reset_program_ports.py`, paired with Triton's file of the same name: real native request classes and shared boundary bindings supply the exact view and output types to shared validation. Both checkers report this block; this CPD span is one line shorter than the jscpd span. |
| python | `510e233f1b755ad8f1071eacc5e514433b9df5ef20003e9c991244a408b43eff` | `src/python/triton` | Triton `optimizer/reset_program_ports.py`, paired with JAX's file of the same name: real native request classes and shared boundary bindings supply the exact view and output types to shared validation. Both checkers report this block; this jscpd span is one line longer than the CPD span. |
| python | `dbf0dc3b3c65941457d0821e7395d0ecbaa856f74bc79b157a4aa887e333635b` | `src/python/triton` | Triton `optimizer/reset_program_ports.py`, paired with JAX's file of the same name: real native request classes and shared boundary bindings supply the exact view and output types to shared validation. Both checkers report this block; this CPD span is one line shorter than the jscpd span. |
| python | `6d5ba19eee036a6b549c8810a2241da6879dc099d8d3c107464cb53b2bd33d41` | `src/python/triton` | The one-addition Triton reduction combiner `_add_pair` in `kernels/_common_triton.py`, paired with `optimizer/device_program/programs.py`. ARCH-001 disallows optimizer-to-kernel imports and the registered layout provides no joint Triton-compiled module for these consumers. |
| python | `b5928f4d1d12ecb8064437fafad8e7df57f7c1f66a3ee101d418a71418b704cf` | `src/python/triton` | The one-addition Triton reduction combiner `_add_pair` in `optimizer/device_program/programs.py`, paired with `kernels/_common_triton.py`. ARCH-001 disallows optimizer-to-kernel imports and the registered layout provides no joint Triton-compiled module for these consumers. |
| python | `35f09282ce07d2241463b8916924653f21a6ec4cf5fe46a194f345cf9477b3fe` | `src/python/shared` | Signed first-moment q8 table `_SIGNED_WORD_HEX` in `optimizer/state/q8_codebook.py`, paired with the canonical reference's `optimizer/state_persistence/_codebook_data.py`. The engine does not import numerical answer tables from the canonical reference. |
| python | `fa5aa91a53e7ff182cd9593d380d8d71faca93056d7aca42fe37cf6e66565bc2` | `src/python/shared` | Unsigned second-moment q8 table `_UNSIGNED_WORD_HEX` in `optimizer/state/q8_codebook.py`, paired with the canonical reference's `optimizer/state_persistence/_codebook_data.py`. The engine does not import numerical answer tables from the canonical reference. |
| python | `a9f8f6409c45abff873101a395460ddd900214f25832cf6305a12d89b9dfb09a` | `canonical-reference` | Signed first-moment words in `optimizer/state_persistence/_codebook_data.py`, paired with the Python family's `optimizer/state/q8_codebook.py`. OPT-STATE-001 fixes the words; the reference holds its own expected words rather than judging the engine against its own table. |
| python | `4f3d77f9c459672cf46355abaa6ff45fc4597756ec989a5fbbf46479dcbfed6b` | `canonical-reference` | Unsigned second-moment words in `optimizer/state_persistence/_codebook_data.py`, paired with the Python family's `optimizer/state/q8_codebook.py`. OPT-STATE-001 fixes the words; the reference holds its own expected words rather than judging the engine against its own table. |
| python | `7145202bd1eb9b80c32a7267ae18f90741a69ecc6389a0a25479f49b045f79ac` | `src/python/triton` | First-pass tile loads in `kernels/rms_norm/_rms_norm_triton.py`'s `_rms_norm_input_gradient_kernel`, paired with its second pass: residual, scale and gradient contribute to a projection over the whole row. Keeping the three `_load_vector_value` calls beside the reduction exposes its operands. |
| python | `5bd9af447e3c041d3f9adf211f2c724c89804ac11f36ec5f35516c551415e471` | `src/python/triton` | Second-pass tile loads in `kernels/rms_norm/_rms_norm_triton.py`'s `_rms_norm_input_gradient_kernel`, paired with its first pass: the gradient uses the completed row projection. Keeping the three `_load_vector_value` reload calls beside the gradient exposes the dependency at the point of use. |
| rust | `a9a3e88decc65678cbfb8c33d5bbddd4b6ff31d9accb8f8f8931ce76e85c1988` | `src/rust/burn` | `engine/training/projection_training/result.rs`, paired with `engine/training/residual_block_training/result.rs`: direct getters expose their own fields. The four common gradient getters are field borrows; only the residual-block result owns the down-weight gradient. A shared representation or getter macro would hide the result's field surface. |
| rust | `a7a9686bd0a3c2d41591bd860c31b87114627b9a40a5264699c8a80ca2b5caa9` | `src/rust/burn` | `engine/training/residual_block_training/result.rs`, paired with `engine/training/projection_training/result.rs`: direct getters expose their own fields. The four common gradient getters are field borrows; only this result owns the down-weight gradient. A shared representation or getter macro would hide the result's field surface. |
| rust | `1f00c82023de83fb39176f38361d7740e85db2a9b011716e8baef3a9683613df` | `src/rust/burn` | Burn `src/lib.rs` test module declarations, paired with CubeCL `src/lib.rs`: crate-local `#[cfg(test)] mod` declarations mount individual tests inside Burn, with eight counterpart names in CubeCL. They contain no test behavior. |
| rust | `a875906e6de4164095e5071c159c1118bbc6825de5aec482690ad9eabe6ec5b6` | `src/rust/cubecl` | CubeCL `src/lib.rs` test module declarations, paired with Burn `src/lib.rs`: crate-local `#[cfg(test)] mod` declarations mount individual tests inside CubeCL, with eight counterpart names in Burn. They contain no test behavior. |
| rust | `e5d3e5de6cfdec0e75f992a696074dad68c80f93d68554d567979669945a12f1` | `src/rust/burn` | Named `#[case]` attributes of the CPU graph test in `engine/graph_execution/when_cpu_graph_is_executed_tests.rs`, paired with the independent reverse test in the same file. Both use four BF16 cases; the graph test also uses four FP32 cases. Keeping the attributes on each function makes the named test matrix visible where it runs. |
| rust | `5d4af1629390df82a4932b838afe61e4dbdabf6014b16aaea334c57625e87792` | `src/rust/burn` | Named `#[case]` attributes of the independent CPU reverse test in `engine/graph_execution/when_cpu_graph_is_executed_tests.rs`, paired with the graph test in the same file. This test takes only the four common BF16 cases. Keeping the attributes on each function makes the named test matrix visible where it runs. |
| cpp | `04662c52e02474e9c0671ec4c8c59db24b6b83b40f82d7a3f9a650733765c86a` | `src/cpp/hip` | Keep the kernel-error switch with KernelErrorCode: its cases spell the public error identifiers, not graph parameter roles. |
| cpp | `0617d79ed8b8192ee10217195f2212f2d2fc70797ec9292718e9fcf0378b11cd` | `src/cpp/kokkos` | Dense forward checks two matrices and a bias vector. Keep the rank checks beside the dimensions they protect so swapping weight and bias is visibly wrong. |
| cpp | `0b831f0995d1dcd22c8ca08de175f3342b8c9196636062b4f1e504d064f68e22` | `src/cpp/kokkos` | The softmax result records a logits-gradient shape and the source probability and class-index views. A generic result constructor would obscure those roles. |
| cpp | `26075ebc536fe23e7257d3fe8c3d46e2551d97ec473c68c7de6cc5cd74592573` | `src/cpp/configuration` | The graph role switch maps model parameters to their public names. Sharing it with HIP's error switch would couple unrelated closed registries. |
| cpp | `376a68d25d94eb189a093d3f1507bd34dc04b3c137397832e6c20f7631cd9c71` | `src/cpp/kokkos` | RMSNorm backward launches the input derivative before finishing the scale-gradient reduction. The order and error attribution belong with these derivatives. |
| cpp | `3e713e0102e84f0b12798718c76da008a3dad59d0009373708d68f505769a80d` | `src/cpp/kokkos` | Softmax backward reports probability minus one-hot, followed by batch division and upstream scaling. Keep that evidence beside the logits-gradient result it describes. |
| cpp | `4879da83f6c4fee5fdefa2a9e562683c61f9702726f7022d070817843d581df0` | `src/cpp/hip` | The residual bypass and down-result gradient share a launch whose success is checked before down projection. Keep that transition next to the operation it guards. |
| cpp | `535730259859c9dd2724d6bc1eb9d5e066cc9db88cb539514d34e2d91505f8d4` | `src/cpp/diagnostics` | The layer diagnostics table binds activation and gradient norms to layer signals. Keep those bindings local so the layer and neuron metric definitions remain independently readable. |
| cpp | `53c4234720a80260429f8ec33c35bd5987bc2faa110af8cabb87cb8ddfa79688` | `src/cpp/kokkos` | MSE backward declares a factor of two and division before upstream scaling. Its numeric route and prediction-gradient result should not be expressed through softmax terminology. |
| cpp | `586e3a731c0f18618990711166241736d763492c27383c7337f3bb644205f2fd` | `src/cpp/kokkos` | The dense forward signature and adjacent checks identify the bias as rank one. The backward signature instead takes an upstream matrix; unifying the two would blur that distinction. |
| cpp | `5fcb0f0f9b8166c582338e019258045ce6064acbc283db7ac58426c78364bcc1` | `src/cpp/kokkos` | The dense backward signature names the result gradient explicitly and checks it as a matrix. Forward takes a bias vector in the analogous position. |
| cpp | `6c0753b296dedce629b7acc3a9b63a11aa5edcc110112ecaea8d21a9342cd407` | `src/cpp/kokkos` | Dense backward stores separate weight and bias gradient shapes and identifies the upstream view. Keep that result boundary distinct from the single dense forward output. |
| cpp | `7232c08a35c9979a1390d438d7a900fd5af199d094de79e8bba3b131d79cdcab` | `src/cpp/hip` | The fused backward kernel reads up and gate projections for two gradient outputs. Keep its bounds check beside its own buffer list rather than sharing the standalone SiLU signature. |
| cpp | `77474d8c1351bed2ee422e5e73a4782677ea973e703811fe9b66062cec8f8864` | `src/cpp/hip` | The fused backward kernel also loads the upstream gradient after both projections. A common prologue with forward would obscure that third input. |
| cpp | `77644bc215159291b8dfcaadeec1f52f646571469cafffe5941cf4ced731ffcb` | `src/cpp/kokkos` | Forward must store the inverse RMS before the normalization kernel reads it. Keep those two launches in order at the call site rather than combining them with backward launches. |
| cpp | `78c68f43eeb73255ff5f8a66c07bba736d48b27c41a1eb2c194a593b1dd49bae` | `src/cpp/hip` | SwiGLU forward bounds the launched row before reading both projections for one activation output. SiLU backward has a different input and output contract. |
| cpp | `7be26284169d6ac5976dc8cdf79ebc9e502a77d2aedfcb2503b14a455a91cd72` | `src/cpp/hip` | SiLU backward reads a gate and its upstream gradient to produce one derivative. The fused backward kernel also needs an up projection and a second output. |
| cpp | `7e84294a0a9ce4818e78e9ee9d63b054b9f91974262bbca6d232fc2d01ffdcd9` | `src/cpp/diagnostics` | The neuron diagnostics table binds activation and gradient statistics to neuron signals. A common table with layer metrics would hide which requests each evaluator accepts. |
| cpp | `80c6809bf19739d34450ae3db0f2eced5de8cc3936bd913aa7c2e6c9958b0b7a` | `src/cpp/hip` | The standalone SiLU kernel uses the shared matrix-index helper but reads an upstream gradient, not the second forward projection. Keep these loads explicit. |
| cpp | `8809660252875dbcf8fa46f6ad72f943f424c0fe15319a160679cc78c967c4bc` | `src/cpp/hip` | SwiGLU forward selects its nonfinite-status bit immediately after reading both projections. Keep the mask with this computation rather than routing it through a common launch prologue. |
| cpp | `8a0007311c82207846dc3d8511c7ebe43ce00d9cf3f9f10f7d49d52e82b4914b` | `src/cpp/kokkos` | RMSNorm forward records that statistics are stored before normalization and returns the statistic shape with its outputs. Backward has a different reduction order and result. |
| cpp | `936a79d2ace2849f4df6cf9e0c5b9acdf25e7d7ccd845c44d682e6d4047b0e93` | `src/cpp/kokkos` | RMSNorm backward checks the retained row statistic and scale as vectors and the upstream gradient as a matrix. Keep these checks beside the gradient shapes they protect. |
| cpp | `c3885fc5a3c233ba92dabf66ac3ef31011bba88cfdcde278e7b58202b1c96240` | `src/cpp/kokkos` | The SiLU result records the sign-selected derivative route and gate and gradient view provenance. These are not the logits and class-index roles used by softmax. |
| cpp | `c4d90c977f33aa54473ce21bc91ef59b9f538bbe6ec08afcd7956dc30bc2244f` | `src/cpp/kokkos` | Dense forward returns one value tensor and records the input, weight and bias view classes. The analogous backward object describes several gradients instead. |
| cpp | `cc9e6904d2b08c69d0ab8b86f99adff0b9d653e985a2c3c371f907198c61cded` | `src/cpp/kokkos` | AdamW updates the running beta products used for bias correction and binds the inputs and outputs of the parameter update. Reset checks and copies stored moments instead; keep each functor's storage contract explicit. |
| cpp | `dc5c8046a0cf1b9338a5318116dd9d85fcbf6105f7e8ec60054faf060e1fad6c` | `src/cpp/kokkos` | RMSNorm backward advertises a projection followed by scale-gradient reduction and returns gradient storage. Forward reports statistics and normalized outputs instead. |
| cpp | `eaac6de041004e83fc50b1f192ab3713a1602db1cecf9378bade75c05f879c26` | `src/cpp/kokkos` | Dense requires rank-two input and weight and rank-one bias. RMSNorm uses different tensor roles; the shared rank-check primitive suffices without a shared list of checks. |
| cpp | `eccd32b457c03b4515a86916e4d45603d1ee570b507c73cfd96b1301b38a7e2c` | `src/cpp/kokkos` | SwiGLU backward takes up projection, raw gate and upstream gradient as matrices. Explicit named checks make a swapped projection diagnosable at the operator boundary. |
| cpp | `f67876d4d50cc55910be0968879e9a40838b36316765d9bb0594de494449fee5` | `src/cpp/hip` | The fused SwiGLU reverse launch produces up and gate gradients before their projections run. Keep its launch check and the next stage adjacent in the backward sequence. |
| cpp | `ff5dfab8b80cccbf5aed5674a789805ad2252d1bf1be2d6004658928b3a060f9` | `src/cpp/kokkos` | Reset checks moment state before copying it and declares separate quantized code and scale buffers. AdamW's parameter-update functor cannot express that reset contract. |
