# Migrate from 0.6 to 0.7

0.7.0 replaces the callback API of `oidn-webgpu` with `loadDenoiser` and a promise-based `denoise`. Every 0.6 form still works in 0.7.x and logs no warnings, so you can upgrade first and migrate call sites one at a time. The full API is in the [browser guide](web.md); the release notes are in [CHANGELOG.md](../CHANGELOG.md#070---2026-12-10).

- [Typical flow: before and after](#typical-flow-before-and-after)
- [Deprecated forms](#deprecated-forms)
- [Behavior changes to check](#behavior-changes-to-check)

## Typical flow: before and after

0.6:

```ts
import { initUNetFromURL } from 'oidn-webgpu';

const unet = await initUNetFromURL('/weights/rt_hdr_alb_nrm.tza', { device }, { hdr: true, aux: true });

const abort = unet.tileExecute({
  color: { data: colorBuffer, width, height },
  albedo: { data: albedoBuffer, width, height },
  normal: { data: normalBuffer, width, height },
  done(output) {
    present(output.data);
  },
  error(reason) {
    console.error(reason);
  }
});
// later: abort();
```

0.7:

```ts
import { loadDenoiser } from 'oidn-webgpu';

const denoiser = await loadDenoiser('/weights/rt_hdr_alb_nrm.tza', { device, hdr: true }); // aux comes from the weights
await denoiser.prepareForImage(width, height); // optional: compile before the first frame

const controller = new AbortController();
try {
  const { output } = await denoiser.denoise(
    {
      color: { data: colorBuffer, width, height },
      albedo: { data: albedoBuffer, width, height },
      normal: { data: normalBuffer, width, height }
    },
    { signal: controller.signal }
  );
  present(output.data);
} catch (error) {
  if ((error as DOMException).name !== 'AbortError') console.error(error);
}
// later: controller.abort();
```

## Deprecated forms

| 0.6 form | 0.7 replacement | Notes |
| --- | --- | --- |
| `unet.tileExecute({ color, albedo, normal, done, error, progress, ...options })`, returns an abort function | `await denoiser.denoise({ color, albedo, normal }, { signal, progress, ...options })` | `done(output)` becomes the resolved `output`, `error(reason)` a rejection, and the abort function an `AbortController`. `tileExecute` keeps its 0.6 contract: input validation errors throw synchronously, each run ends with exactly one `done` or `error` call unless aborted, and nothing is called after an abort. |
| `wholeImage: true` (`tileExecute`, `prepareForImage`) | `tiling: 'none'` | `tiling` wins when both are given. |
| `wholeImage: false` | `tiling: 'auto'`, or remove it while `DenoiserOptions.tiling` is `'auto'` | Automatic routing, including row strips. |
| `initUNetFromURL(url, { device }, options)` and `initUNetFromBuffer(buffer, { device }, options)` | `loadDenoiser(source, { device, ...options })` | The wrappers also accept `(source, options)`; a third argument selects the 0.6 form. `initUNetFromURL` still does not check the HTTP status; `loadDenoiser` rejects on a non-OK status. `loadDenoiser` also takes a `URL` or `Uint8Array`. |
| `UNet` class | `Denoiser` | Same class: `instanceof` works with either name. |
| `UNetOptions`, `UNetExecutionStats`, `UNetEngineSetting` types | `DenoiserOptions`, `DenoiseStats`, `EngineSetting` | Type aliases. |
| `aux: true` / `false` matching the weights | Omit `aux` | Inferred from the weights. A value that does not match the weights still throws. |
| Top-level `engine`, `kernel`, `gemm`, `subgroupMatrix` | `experimental: { engine, kernel, gemm, subgroupMatrix }` | A field in `experimental` wins over the top-level one. Not covered by semver. |
| `maxTileSize: N` with `dynamicTile: false` | `tiling: { tileSize: N }` | Fixed, deterministic tiles without row strips. |
| `maxTileSize: N` alone | Remove it, or `tiling: 'tiles'` to opt out of row strips | Adaptive rectangular tiles, at most 512 pixels. |
| `dynamicTile: true` | Remove it | Adaptive tiles are the default. |
| `dynamicTile: { targetTileTimeMs }` | `targetSubmitMs` | `targetSubmitMs` wins when both are given. The other `dynamicTile` object fields keep tuning adaptive tiles. |
| `unet.profileNextExecution()` + `unet.getLastExecutionProfile()` | `denoise(inputs, { profile: true })`, then read `profile` from the result | `profileNextExecution()` also applies to the next `denoise` call, but only `profile: true` puts the profile in the result. |
| `parseTZA`, `planTileGrid`, `detectUNetModelSpec`, `validateUNetModel`, `OIDN_UNET_*_SPEC`, `optimizeModelGraph`, `planModelExecution`, `NativeUNetExecutor`, `resolveNativeUNetPrecision`, `selectSubgroupMatrixConfig`, `WebNNUNetExecutor` and their types from `oidn-webgpu` | The same names from `oidn-webgpu/advanced` | See [Low-level exports](web.md#low-level-exports). |

Since 0.7.1, `maxTileSize`, `dynamicTile: false` and `tileOverlap` size rectangular tiles only and keep row strips, so 0.6 code that sets them gets the default speed-up. While `tiling` is not given, `maxTileSize` caps rectangular tiles and disables automatic larger tiles, and `dynamicTile: false` fixes the rectangular tile edge at `maxTileSize` (default 512). An explicit `tiling`, as the default or per call, overrides both. To keep 0.7.0 behavior, or to bound library buffer memory below the 448 MiB strip budget, use `tiling: 'tiles'` or `tiling: { tileSize }`.

## Behavior changes to check

These apply even if you keep the 0.6 call forms.

- **Row strips by default; first frame compiles.** With default options, FP16 and `GPUBuffer` inputs, an image that needs more than one tile runs as full-width row strips from its first frame. The first frame of each new image size waits for strip shader compilation (about 140–170 ms on an NVIDIA RTX 4060 Laptop GPU). Call `await denoiser.prepareForImage(width, height)` during loading. See [Warm up](web.md#warm-up) and [Tiling and scheduling](web.md#tiling-and-scheduling).
- **GPU buffers need `STORAGE | COPY_SRC`.** The library picks one tile, strips or rectangular tiles at run time, and the multi-tile routes copy the color buffer. Create every input `GPUBuffer` with `GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC`. A missing flag rejects `denoise` with the `GPUError` (or calls `tileExecute`'s `error`) instead of reporting success.
- **Validation errors reject.** `denoise` never throws synchronously: missing or unexpected `albedo`/`normal`, size mismatches and unsupported `tiling` values reject the promise. `tileExecute` still throws them synchronously.
- **Whole-image requests fall back.** `wholeImage: true` and `tiling: 'none'` use automatic tiling when the image exceeds the device's buffer or dispatch limits, instead of failing.
- **`quality` is new.** It accepts `'high'` (default), `'balanced'` and `'fast'` for parity with the native tiers. In the browser, `'balanced'` and `'fast'` currently produce the same output as `'high'`.
- **No warnings.** Deprecated forms keep working in 0.7.x without console warnings. Their TypeScript declarations carry `@deprecated`, so editors and linters flag the remaining call sites.
- **`require` and deep imports.** The package now has an `exports` map. `require('oidn-webgpu')` loads the UMD bundle, and existing `lib/*`, `dist/*` and `src/*` deep imports keep resolving.
