# AGENTS.md

Guidance for coding agents (and humans) changing this repository.

oidn-webgpu runs the Open Image Denoise U-Net on WebGPU. One TypeScript core in `src/` powers two runtimes: the browser package (npm `oidn-webgpu`) and a native library, where scriptc compiles the core into a static library that the Rust crate in `native/` replays on wgpu (Rust and C APIs).

## Repository map

```
src/              TypeScript library: shared core + browser runtime
src/native/       Native core entry for scriptc (program recording, wire formats)
native/           Rust crate oidn-webgpu-native: wgpu replay, Rust Denoiser, C API
native/include/   Public C headers (ABI)
tests/            node:test suites; they import built output from lib/ and dist/
examples/         Browser demo pages (served by `npm run dev`)
benchmarks/       Browser, native and OIDN SDK comparisons (need Chrome and/or a GPU)
scripts/          Model inspection, native build/package/check, GPU kernel checks
weights/          Upstream OIDN TZA weights (binary, Apache 2.0); used by tests and examples
docs/             User guide (web.md) and contributor guide (development.md)
plans/            Maintainer working notes, in Chinese; not user documentation
```

Read [docs/development.md](docs/development.md) for the architecture diagram and the full list of shared vs. browser-only files.

## Commands

Run from the repository root.

```bash
npm ci
npm run test:fast -- tests/tilePlanner.test.mjs              # local iteration; checks build cache, selects test files
npm test                                                    # builds lib/ + dist/, runs unit tests; no GPU
cargo test --manifest-path native/Cargo.toml                # native unit tests; no GPU
cargo test --manifest-path native/Cargo.toml -- --ignored   # native GPU tests
npm run native:build                                        # C package in .native-build/package
```

Benchmarks and GPU checks: [docs/development.md#benchmarks-and-gpu-checks](docs/development.md#benchmarks-and-gpu-checks).

Use `npm run test:fast -- <related test files>` during iteration; it builds only the imported artifacts. Omit filenames to run all JS tests. For native iteration, select `--lib` and/or `--test <name>` to avoid rebuilding unrelated examples and benchmarks. Follow the [validation scope](docs/development.md#validation-scope) for final checks; run each required complete suite once after the relevant changes settle.

## Rules

1. **Shared core affects native.** The shared sources in `src/native/core-inputs.json` and `src/native/*` affect the native library. Keep the input list in sync when shared imports change; `tests/buildInputs.test.mjs` checks it against the core entry's transitive imports. Run both JS and native unit tests for shared implementation changes. Native-only profile/input-list changes need the dependency check and native tests.
2. **Keep shared code scriptc-compatible.** No DOM or browser globals; GPU access only through the `OIDNGPU*` types in `src/gpuTypes.ts`. Async GPU code goes in browser-only files (`src/nativeUNet.ts`, `src/UNet.ts`).
3. **Wire formats change in pairs.** The config and program formats documented at the top of `src/native/program.ts` are parsed by `native/src/lib.rs`. Change both sides and bump the format version.
4. **The C header is an ABI.** `native/include/oidn_webgpu.h` must match `native/src/capi.rs`: function signatures, struct layout and enum values. Follow the header's versioning (`OIDNW_API_VERSION` and `oidnw_api_version()`): a library is compatible when its major matches the header and its minor is at least the header minor; patch is ignored. Minor versions may add functions, enum values, flag bits and extension structures linked through `next`, but cannot change existing structure layouts; removals and layout changes need a major bump. `native/tests/abi.c` checks defaults and error reporting.
5. **wgpu is pinned to `=30.0.1`.** Rust hosts must share the exact version, so changing it is a breaking change.
6. **CI has no GPU.** Unit tests use mock devices. For kernel, precision or tiling changes, run the GPU checks on real hardware; if you cannot, say in your summary that GPU execution was not verified.
7. **Changelog.** Record only user-visible changes to the core library (browser or native): public APIs, denoising behavior or output, performance, compatibility, and requirements for using the library. Exclude repository tooling, CI and release workflows, documentation-only or example-only edits, tests, benchmarks, branding and social previews, and internal maintenance unless they change these library behaviors. Eligible changes go under `[Unreleased]`, with migration notes for breaking changes: native library changes (Rust crate, C/C++ headers and packages, CUDA adapter) in `native/CHANGELOG.md`, browser library changes in `CHANGELOG.md`. Experimental options (`engine: 'webnn'`, `kernel`, `gemm`, `subgroupMatrix`) are not covered by semver.
8. **Generated files stay out of git:** `lib/`, `dist/`, `.native-build/`, `native/target/`, `benchmarks/results/`. Do not modify files in `weights/`.
9. **Plans stay local.** Do not add or commit files under `plans/`.
10. **Keep validation reports in the conversation.** Do not include testing or validation details in notes, code comments, or commit messages. Report them separately in the conversation.

## Code structure rules

These rules keep the runtime maintainable. `tests/codeRules.test.mjs` enforces the mechanical parts.

1. **Generate code from structure; never patch generated text.** WGSL and other generated code come from generators whose variants are typed options. Do not derive a variant by applying `replace`, `replaceAll`, regular expressions, `split`/`indexOf` or string concatenation to code that another function already produced. Add an option to the generator instead and branch on it where the code is built. The test rejects `replace`, `replaceAll`, `exec` and `new RegExp` in `src/`. Its exception list holds only existing lines; never add to it.
2. **Fix the abstraction, not the symptom.** If a change only works through a workaround (text patching, reaching into private fields, duplicating a code path with small edits, special-casing one model or size by name), stop and change the owning abstraction. If that is too large for the task, report it instead of landing the workaround.
3. **Normalize at the boundary.** Public options, deprecated aliases and defaults resolve in one function at the API boundary into one internal type. Internal code reads only the normalized form and never checks for deprecated names.
4. **One definition per policy.** Budgets, limits, alignments, thresholds and kernel tables are defined once and imported. Do not copy a number or a rule into a second place.
5. **Keep units small.** New files stay at or under 800 lines; files above that may shrink but not grow (caps in the test). Split a function that mixes concerns (validation, planning, execution, scheduling, settlement) into separate functions or modules before adding to it. Prefer one module per concern over one module per feature path.
6. **Test through public APIs or injected seams.** New tests do not assign private (`_`-prefixed) fields. Add a small internal seam, such as an injected executor or factory, when a test needs control. The test caps the existing count; lower the cap as tests migrate.
7. **Lower ratchets in the same change.** When a change removes an exception, shrinks a capped file or removes private-field assignments, lower the matching entry in `tests/codeRules.test.mjs`.

## Documentation rules

- Update the document that owns the changed API; the ownership table is in [docs/development.md#documentation-map](docs/development.md#documentation-map). When you add, rename or re-scope a doc, update the index in [llms.txt](llms.txt) too.
- `native/README.md` is also copied to the native package root as `README.md`. Its relative links may only point inside `native/` (`include/`, `examples/`), so they resolve in both places. Link anything else with an absolute `https://github.com/pissang/oidn-webgpu/...` URL.
- Style: English; facts, defaults, units and ranges instead of adjectives. Options go in tables (name, type, default, meaning), contracts in bullet lists, commands in copy-pasteable blocks run from the repository root. State each fact once and link to it elsewhere.

## Before you finish

- [ ] Checks for the changed scope pass; see [validation scope](docs/development.md#validation-scope). Documentation-only changes need no builds or tests.
- [ ] Run `npm test` once for JS/TypeScript implementation or JS build/test tooling changes. Browser-only changes need no native checks.
- [ ] Run native unit tests once for shared implementation, native Rust or native build dependency changes. Rust-only changes need no npm checks.
- [ ] Build affected examples, ABI consumers or packages only when those surfaces change; ordinary runtime edits need no release package or publication dry run.
- [ ] Docs reflect changed usage; changelog entries follow rule 7.
- [ ] The change follows the [code structure rules](#code-structure-rules): no text patching of generated code, no new workaround paths, and ratchets in `tests/codeRules.test.mjs` lowered where the change allows.
- [ ] Your summary says what was and was not verified on a GPU.
