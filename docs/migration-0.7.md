# Migrate from 0.6 to 0.7

0.7 replaces the callback API of `oidn-webgpu` with `loadDenoiser` and a promise-based `denoise`. Every 0.6 form still runs in 0.7.x without throwing, so you can upgrade first and migrate call sites one at a time. Each deprecated form logs one `console.warn` per page that names its replacement. The full API is in the [browser guide](web.md); the release notes are in [CHANGELOG.md](../CHANGELOG.md).

0.7.0 was withdrawn from npm; install 0.7.1 or later. Options that only 0.7.0 had (`tiling`, `quality`, `DenoiseOptions.tileOverlap`) were removed; see [Options from 0.7.0](#options-from-070).

- [Typical flow: before and after](#typical-flow-before-and-after)
- [Deprecated forms](#deprecated-forms)
- [Options from 0.7.0](#options-from-070)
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
  wholeImage: true,
  progress(output, tileData, tile, index, count) {
    console.log(`tile ${index + 1}/${count} at ${tile.x},${tile.y}`);
  },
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
await denoiser.prepareForImage(width, height, { priority: 'throughput' }); // optional: compile before the first frame

const controller = new AbortController();
try {
  const { output } = await denoiser.denoise(
    {
      color: { data: colorBuffer, width, height },
      albedo: { data: albedoBuffer, width, height },
      normal: { data: normalBuffer, width, height }
    },
    {
      signal: controller.signal,
      priority: 'throughput',
      progress({ region, index, count }) {
        console.log(`part ${index + 1}/${count} at ${region.x},${region.y}`);
      }
    }
  );
  present(output.data);
} catch (error) {
  if ((error as DOMException).name !== 'AbortError') console.error(error);
}
// later: controller.abort();
```

## Deprecated forms

Forms marked **no effect** are accepted, log a warning and change nothing; remove them. The others keep working, log a warning, and map to their replacement.

| 0.6 form | Replacement | Notes |
| --- | --- | --- |
| `unet.tileExecute({ color, albedo, normal, done, error, progress, ...options })`, returns an abort function | `await denoiser.denoise({ color, albedo, normal }, { signal, progress, ...options })` | `done(output)` becomes the resolved `output`, `error(reason)` a rejection, and the abort function an `AbortController`. `tileExecute` keeps its 0.6 contract: input validation errors throw synchronously, each run ends with exactly one `done` or `error` call unless aborted, nothing is called after an abort, and `progress` keeps its positional arguments. |
| `progress(output, tileData, tile, index, count)` (`tileExecute`) | `progress({ output, data, region, index, count })` (`denoise`) | `data` is `tileData` and `region` is `tile`. |
| `wholeImage: true` (`tileExecute`, `prepareForImage`) | `priority: 'throughput'` | `priority` wins when both are given. Falls back to the `'responsive'` route when the image exceeds the device limits instead of failing. |
| `wholeImage: false` | Remove it | `priority: 'responsive'` is the default. |
| `tileOverlap` (`tileExecute`, `prepareForImage`) | Remove it | **No effect.** Rectangular tiles always use half the receptive field, rounded up to 16 pixels. |
| `maxTileSize` | Remove it | **No effect.** |
| `dynamicTile` (`true`, `false` or an object) | Remove it; use `targetSubmitMs` instead of `dynamicTile.targetTileTimeMs` | **No effect.** `targetSubmitMs` sets the GPU time per submission. |
| `initUNetFromURL(url, { device }, options)` and `initUNetFromBuffer(buffer, { device }, options)` | `loadDenoiser(source, { device, ...options })` | The wrappers also accept `(source, options)`; a third argument selects the 0.6 form. `initUNetFromURL` still does not check the HTTP status; `loadDenoiser` rejects on a non-OK status. `loadDenoiser` also takes a `URL` or `Uint8Array`. |
| `aux: true` / `false` matching the weights | Remove it | Inferred from the weights. A value that does not match the weights still throws. |
| Top-level `engine`, `kernel`, `gemm`, `subgroupMatrix` | `experimental: { engine, kernel, gemm, subgroupMatrix }` | A field in `experimental` wins over the top-level one. Not covered by semver. |
| `unet.profileNextExecution()` + `unet.getLastExecutionProfile()` | `denoise(inputs, { profile: true })`, then read `profile` from the result | `profileNextExecution()` also applies to the next `denoise` call, but only `profile: true` puts the profile in the result. |
| `getRuntimeInfo().kernel`, `.webnn`, `.dynamicTile` | `getRuntimeInfo().debug.kernel`, `.debug.webnn`, `.debug.tileController` | Same values. `dynamicTile.enabled` is `true` and `maxTileSize` is 512, since the tile options have no effect. Reading them logs no warning. |
| `getRuntimeInfo().lastExecution.tileCount`, `.tileTimeMs` | `lastExecution.parts`, `.submitMs`; `denoise` also returns them in `stats` | Same values. The other 0.6 fields (`width`, `height`, `tileColumns`, `tileRows`, `tileOverlap`, `inputPixelCount`, `inputShapeCount`) are unchanged. Reading them logs no warning. |
| `UNet` class | `Denoiser` | Same class: `instanceof` works with either name. Type-only and import-only, so no warning. |
| `UNetOptions`, `UNetExecutionStats`, `UNetEngineSetting` types | `DenoiserOptions`, `DenoiseExecutionInfo` (or `DenoiseStats` for `denoise` results), `EngineSetting` | Type aliases; no warning. |
| `parseTZA`, `planTileGrid`, `detectUNetModelSpec`, `validateUNetModel`, `OIDN_UNET_*_SPEC`, `optimizeModelGraph`, `planModelExecution`, `NativeUNetExecutor`, `resolveNativeUNetPrecision`, `selectSubgroupMatrixConfig`, `WebNNUNetExecutor` and their types from `oidn-webgpu` | The same names from `oidn-webgpu/advanced` | Import-only, so no warning. See [Low-level exports](web.md#low-level-exports). |

## Options from 0.7.0

0.7.0 was published briefly and withdrawn. 0.7.1 replaces its new forms; code written for 0.7.0 still type-checks, runs and produces the same output, and each replaced form logs one warning.

| 0.7.0 form | 0.7.1 |
| --- | --- |
| `tiling: 'none'` (load time or per call) | Maps to `priority: 'throughput'` with a warning. Pass `priority: 'throughput'` to `denoise` instead. |
| `tiling: 'auto'`, `'tiles'` or `{ tileSize }` | **No effect**, with a warning. Remove it. |
| `quality` | **No effect**, with a warning. Its three values produced the same output in the browser. |
| `DenoiseOptions.tileOverlap` | **No effect**, with a warning. |
| `progress(output, tileData, tile, index, count)` on `denoise` | `progress({ output, data, region, index, count })`. A callback that declares two or more parameters still receives the positional arguments, with a warning. A 0.7.0 callback that declares only `output` receives the event object instead: read `event.output`. |
| `stats.tiling`, `stats.tileCount`, `stats.tileTimeMs` and the grid in `stats` | `stats.route` (`'whole' \| 'strips' \| 'tiles'`), `stats.parts`, `stats.submitMs`; the grid is in `getRuntimeInfo().lastExecution`. The 0.7.0 fields stay readable, with a warning, but are not enumerated. `tiling: 'none'` corresponds to `route: 'whole'`. |
| `getRuntimeInfo().quality`, `.tiling` | Removed |

## Behavior changes to check

These apply even if you keep the 0.6 call forms.

- **One warning per deprecated form.** Each deprecated option or call logs one `console.warn` per page, prefixed `oidn-webgpu:`, that names the replacement and links this guide. TypeScript declarations carry `@deprecated`, so editors and linters flag the remaining call sites too.
- **Tile options have no effect.** `maxTileSize`, `dynamicTile` and `tileOverlap` no longer change the tile size, overlap or route; tiled output is the same as with the defaults.
- **Row strips by default; first frame compiles.** With default options, FP16 and `GPUBuffer` inputs, an image larger than one tile runs as full-width row strips from its first frame. The first frame of each new image size waits for strip shader compilation (about 140–170 ms on an NVIDIA RTX 4060 Laptop GPU). Call `await denoiser.prepareForImage(width, height)` during loading. Strips can use up to the 448 MiB library buffer budget. See [Warm up](web.md#warm-up) and [Sharing the GPU](web.md#sharing-the-gpu).
- **GPU buffers need `STORAGE | COPY_SRC`.** The library picks the whole image, strips or rectangular tiles at run time, and the multi-part routes copy the color buffer. Create every input `GPUBuffer` with `GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC`. A missing flag rejects `denoise` with the `GPUError` (or calls `tileExecute`'s `error`) instead of reporting success.
- **Validation errors reject.** `denoise` never throws synchronously: missing or unexpected `albedo`/`normal`, size mismatches, an unsupported `priority` and an invalid `inputScale` reject the promise. `tileExecute` still throws input validation errors synchronously.
- **Whole-image requests fall back.** `wholeImage: true` and `priority: 'throughput'` use the `'responsive'` route when the image exceeds the device's buffer or dispatch limits, instead of failing.
- **`require` and deep imports.** The package now has an `exports` map. `require('oidn-webgpu')` loads the UMD bundle, and existing `lib/*`, `dist/*` and `src/*` deep imports keep resolving.
