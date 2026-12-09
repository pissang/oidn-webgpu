# Browser guide

API guide for the npm package `oidn-webgpu`. Sources of truth: [`src/main.ts`](../src/main.ts) (exports, `loadDenoiser`), [`src/UNet.ts`](../src/UNet.ts) (`Denoiser`, `DenoiserOptions`, `denoise`) and [`src/advanced.ts`](../src/advanced.ts) (`oidn-webgpu/advanced`).

- [Requirements](#requirements)
- [Load a model](#load-a-model)
- [Input formats](#input-formats)
- [Run: `denoise`](#run-denoise)
- [Recipes](#recipes)
- [Performance](#performance)
- [Inspect and profile](#inspect-and-profile)
- [Experimental options](#experimental-options)
- [New or custom OIDN models](#new-or-custom-oidn-models)
- [Low-level exports](#low-level-exports)
- [Deprecated APIs](#deprecated-apis)

## Requirements

- A browser with WebGPU.
- Optional device features, used when enabled on the `GPUDevice`:

  | Feature | Effect |
  | --- | --- |
  | `shader-f16` | FP16 activations and weights (default when present) |
  | `timestamp-query` | Per-layer GPU profiling |
  | `subgroups` | Enables faster kernels for selected layers with OIDN Small and Standard FP16 weights |
  | `chromium-experimental-subgroup-matrix` | Enables `experimental.kernel: 'subgroup-matrix'` together with `subgroups` |

Without a `device`, the library requests a high-performance adapter, every feature above that the adapter supports, and the adapter's buffer and workgroup limits. With your own `device`, request these features and limits when you create it; WebGPU cannot enable them later.

## Load a model

```ts
loadDenoiser(source: string | URL | ArrayBuffer | Uint8Array, options?: DenoiserOptions): Promise<Denoiser>
```

A string or URL is fetched; a non-OK HTTP status rejects. The promise resolves after the TZA file is validated and shape-independent shaders are compiled. Pick the weights file with the [table in the README](../README.md#choose-weights).

`DenoiserOptions`:

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `device` | `GPUDevice` | requested by the library | Device to run on; see [Requirements](#requirements). |
| `aux` | `boolean` | from the weights | The model reads albedo and normal: `true` for weights with 9 input channels, `false` for 3. An explicit value that does not match the weights throws. |
| `hdr` | `boolean` | `false` | Color is linear HDR. Must match the weights. |
| `hdrTransfer` | `'pu' \| 'log'` | `'pu'` | `'log'` for RTLightmap weights. Ignored for LDR. |
| `precision` | `'auto' \| 'fp16' \| 'fp32'` | `'auto'` | `auto` uses FP16 when the device has `shader-f16`. `fp16` throws without it. FP16 output differs slightly from FP32. |
| `quality` | `'high' \| 'balanced' \| 'fast'` | `'high'` | Selects a [quality tier](#quality). `fast` is experimental. |
| `tiling` | `Tiling` | `'auto'` | Default spatial partitioning of each `denoise` call: `'auto'`, `'none'`, `'tiles'` or `{ tileSize }`; see [Tiling](#tiling-and-scheduling). |
| `targetSubmitMs` | `number` | `16` | GPU time to aim for per submission, in milliseconds, for rectangular tiles and row strips. |
| `modelSpec` | `UNetModelSpec` | detected | Graph for weights that no built-in descriptor matches; see [New or custom OIDN models](#new-or-custom-oidn-models). |
| `experimental` | `ExperimentalOptions` | `{}` | `engine`, `kernel`, `gemm`, `subgroupMatrix`; see [Experimental options](#experimental-options). |

Loading throws for an unsupported `quality` or `tiling` value and for weights that fail validation.

Call `denoiser.dispose()` to release GPU resources. The shared `GPUDevice` is not destroyed.

## Input formats

All images are RGBA, row-major, top row first, with the same width and height.

| Input | CPU, LDR | CPU, HDR | GPU (`hdr: true`, `aux: true`) |
| --- | --- | --- | --- |
| `color` | `ImageData` | `{ data: Float32Array, width, height }`, linear, nonnegative | `{ data: GPUBuffer \| GPUTexture, width, height }` |
| `albedo` | `ImageData` or `{ data: Float32Array, width, height }` | same as CPU LDR | GPU buffer or texture |
| `normal` | `ImageData` or `{ data: Float32Array, width, height }` | same as CPU LDR | GPU buffer or texture |
| Output | `ImageData`; alpha set to 255 | `{ data: Float32Array, width, height }`; alpha set to 1 | Library-owned `GPUBuffer`, RGBA f32; alpha copied from `color` |

- CPU 8-bit values are divided by 255. Float32 albedo and normal values are used directly in [0, 1]; each guide can independently use either format. Albedo is linear RGB in [0, 1] after normalization.
- Normals use [0, 1] encoding (`n * 0.5 + 0.5`) on both CPU and GPU. OIDN and the [native API](../native/README.md#image-contract) instead take signed [-1, 1] normals.
- CPU HDR color uses the full image's average log luminance to set one exposure scale before the HDR transfer. The scale is undone on output.
- GPU buffers hold tightly packed `vec4<f32>` pixels (16 bytes per pixel) and need `STORAGE | COPY_SRC` usage. The library routes each image to one tile, row strips or rectangular tiles at run time, and the multi-tile routes copy the color buffer. Textures are read with `textureLoad` from a float `texture_2d`.
- GPU HDR color is used at scale 1. Pre-scale the whole image yourself (for example by exposure) if its values are far from 1.
- The GPU output buffer is reused by the next execution and freed by `dispose()`. Copy it if you need it longer.
- Inputs are sanitized like OIDN: NaN becomes 0, then color is clamped to [0, 1] (LDR) or [0, FLT_MAX] after scaling (HDR), and albedo and normals to [0, 1]. The network output is sanitized the same way before the inverse transfer, so output is never NaN or negative and LDR output is at most 1. Extreme HDR input (for example +inf) can still produce +inf output.

## Run: `denoise`

```ts
const { output, stats, profile } = await denoiser.denoise({ color, albedo, normal }, options);
```

| Input | Type | Meaning |
| --- | --- | --- |
| `color`, `albedo`, `normal` | see [Input formats](#input-formats) | `albedo` and `normal` are required exactly when the model reads auxiliary images (`aux`). |

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `signal` | `AbortSignal` | | Cancels the run; see the contract below. |
| `progress(output, tileData, tile, index, count)` | callback, may return a promise | | Called after each tile or strip is submitted on the GPU or written on the CPU. `tile` is the output rectangle `{ x, y, width, height }`. `tileData` holds that rectangle for CPU input and is `undefined` for GPU input. |
| `tiling` | `Tiling` | `DenoiserOptions.tiling` | Spatial partitioning; see [Tiling](#tiling-and-scheduling). |
| `scheduling` | `'event-loop' \| 'animation-frame'` | `'event-loop'` | How JavaScript yields between GPU submissions; see [Tiling](#tiling-and-scheduling). |
| `tileOverlap` | `number` | half the receptive field, rounded up to 16 | Advanced. Context added on each edge shared with another tile. Smaller is faster, with a risk of visible seams. |
| `denoiseAlpha` | `boolean` | `false` | GPU input only: denoise the alpha channel and pass RGB through. |
| `profile` | `boolean` | `false` | Return per-layer GPU timings; see [Inspect and profile](#inspect-and-profile). |

The promise resolves to:

| Field | Type | Meaning |
| --- | --- | --- |
| `output` | see [Input formats](#input-formats) | Full denoised image: same type as CPU `color`, or `{ data: GPUBuffer, width, height }` for GPU input. |
| `stats` | `DenoiseStats` | Statistics of this run, the same object as `getRuntimeInfo().lastExecution` after it. |
| `profile` | `{ totalMs, layers: { id, durationMs }[] }` | Present only with `profile: true` on a device with `timestamp-query` and the WGSL engine. |

Contract:

- `denoise` never throws synchronously. Input validation errors (missing or unexpected `albedo`/`normal`, mismatched sizes of CPU images) reject the promise before any GPU work.
- GPU errors, device loss and exceptions thrown by `progress` reject the promise. WebGPU validation and out-of-memory errors raised while the run encodes and submits its work (for example, an input buffer without `STORAGE` usage) reject it with the `GPUError` when the run completes; `tileExecute` passes it to `error`.
- Aborting `signal` rejects with a `DOMException` named `AbortError`, whatever reason was passed to `abort()`. An already-aborted signal rejects without submitting work. After an abort, `progress` is not called again. A submitted tile may finish after the abort.
- At most one denoising tile is in flight on the GPU.
- For a display or upscaling pass on the same GPU queue, submit the pass from `progress`. The final tile is submitted when `index === count - 1`.
- To restart with new input, abort the previous run first, as the examples do.

## Recipes

### HDR color with auxiliary images

```ts
const denoiser = await loadDenoiser('/weights/rt_hdr_alb_nrm.tza', { hdr: true });

const { output } = await denoiser.denoise({
  color: { data: colorF32, width, height }, // Float32Array RGBA, linear
  albedo: new ImageData(albedoU8, width, height), // 8-bit RGBA
  normal: new ImageData(normalU8, width, height) // 8-bit RGBA
});
// output.data is a Float32Array RGBA
```

### GPU pipeline with a shared device

Keep data on the GPU when your renderer is already WebGPU. Request optional features on your device first. Without `subgroups`, Small and Standard weights cannot use [row strips](#tiling-and-scheduling).

```ts
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
const requiredFeatures = (['shader-f16', 'subgroups', 'timestamp-query'] as const).filter((f) =>
  adapter!.features.has(f)
);
const device = await adapter!.requestDevice({ requiredFeatures });

const denoiser = await loadDenoiser('/weights/rt_hdr_calb_cnrm.tza', { device, hdr: true });

// Input buffers: RGBA f32 with GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC.
const controller = new AbortController();
const { output } = await denoiser.denoise(
  {
    color: { data: colorBuffer, width, height },
    albedo: { data: albedoBuffer, width, height },
    normal: { data: normalBuffer, width, height }
  },
  { signal: controller.signal, scheduling: 'animation-frame' }
);
// output.data: GPUBuffer, RGBA f32, owned by the denoiser
```

See [`examples/gpu.ts`](../examples/gpu.ts) for a complete page.

### RTLightmap weights

```ts
const lightmap = await loadDenoiser('/weights/rtlightmap_hdr.tza', {
  hdr: true,
  hdrTransfer: 'log' // y -> log(1 + y) / log(65505), inverted on output
});
```

## Performance

### Warm up

Shape-specific GPU buffers and pipelines are created the first time a tile shape is seen. Prepare them while a loading state is visible:

```ts
await denoiser.prepareForImage(width, height); // prepare the automatic layout
await denoiser.prepareForImage(width, height, { tiling: 'none' }); // when you pass tiling
```

`prepareForImage` also accepts `tiling` and `tileOverlap`. Pass the same values you will pass to `denoise`; without `tiling` it uses `DenoiserOptions.tiling`. With default options it prepares the row strips that FP16 GPUBuffer inputs use, when the image takes several tiles. Automatic larger tiles may allocate GPU buffers later.

Preparing never releases buffers that a running or completed `denoise` call uses:

- The strip workspace and output of the current image size stay valid. The next `denoise` of the prepared size takes over and releases the previous strips and the previous `output.data`.
- Prepared strips are allocated ahead only when they and the resident strips together fit the 448 MiB budget. Otherwise `prepareForImage` compiles the shaders, and the next `denoise` of that size allocates the strips after releasing the previous ones.

### Tiling and scheduling

`tiling` selects the spatial partitioning, as a `DenoiserOptions` default or per `denoise` and `prepareForImage` call (the per-call value wins):

| `tiling` | Behavior |
| --- | --- |
| `'auto'` (default) | The library chooses one tile, row strips or rectangular tiles, as described below. |
| `'none'` | One tile for the whole image when it fits the device's buffer and dispatch limits; otherwise `'auto'`. One tile is about 6–10% faster than row strips on an Apple M4 Max but submits the whole network at once. |
| `'tiles'` | Rectangular tiles whose output edge adapts between 256 and 512 pixels toward `targetSubmitMs`. |
| `{ tileSize: number }` | Fixed rectangular tiles with this output edge in pixels, aligned down to a multiple of 16 (minimum 16). Deterministic: no row strips, no automatic larger tiles and no adaptation. `tileSize` must be a positive integer. |

An unsupported value makes `loadDenoiser` and `denoise` reject. `stats.tiling` reports what ran: `'none'`, `'tiles'` or `'strips'`; a `{ tileSize }` run reports `'tiles'`, or `'none'` when the image fits one tile.

Rectangular tiles are balanced. Each tile adds `tileOverlap` context only on edges shared with another tile. A tiled image uses up to two input tile sizes.

For built-in models using FP16 GPUBuffer inputs, an image that needs more than one initial tile runs as full-width row strips from its first frame. Strips compute the full-resolution layers in row bands and the downsampled layers over the whole image, so they recompute almost no overlap; on an Apple M4 Max they took 6–10% longer than one whole-image tile. Small and Standard weights require subgroups for this path. The estimated library peak must fit within **448 MiB**, including weights, workspace and output. The first frame of each image size waits for strip shader compilation; call `prepareForImage` while a loading state is visible to compile them earlier. Budget separately for the input buffers supplied by the caller.

An image that fits in one initial tile, a profiled frame, and a size without a fitting strip layout use rectangular tiles. Automatic rectangular tiling aims for `targetSubmitMs` (default 16 ms) per tile. It skips the first frame after workspace creation, then uses two completed, unprofiled frames to choose larger tiles. Larger rectangular layouts use up to 256 MiB of library buffers and must fit the device limits.

The device's `maxBufferSize`, `maxStorageBufferBindingSize`, and `maxComputeWorkgroupsPerDimension` also limit row-strip coverage. Buffer-offset alignment can affect the estimated peak. The library tries shorter strips when a layout exceeds a limit or allocation fails. If no strip layout fits, that size uses rectangular tiles for the rest of the denoiser's lifetime.

| Built-in weights | Estimated maximum 16:9 size with default WebGPU limits | Estimated maximum 16:9 size with sufficient device limits |
| --- | ---: | ---: |
| Standard (`rt_hdr`, `rt_ldr`, `rt_hdr_alb_nrm`, `rt_ldr_alb_nrm`, `rt_hdr_calb_cnrm`) | 2720 × 1530 | 3296 × 1854 |
| Small (`rt_hdr_alb_nrm_small`) | 3440 × 1935 | 3840 × 2160 |
| Large (`rt_hdr_calb_cnrm_large`) | 2208 × 1242 | 2688 × 1512 |

Adaptive rectangular tiles (`'auto'` and `'tiles'`) start at 432 pixels. The smoothed P75 GPU time of completed tiled executions moves the edge used by the next execution toward `targetSubmitMs` in 16-pixel steps between 256 and 512. The cold first tile, cancelled executions and single-tile executions are ignored, and each layout is kept for at least two executions.

`tiling: 'tiles'`, `{ tileSize }` and an explicit `tileOverlap` bypass row strips and automatic larger tiles.

With the default overlap, the default WGSL kernels produce the same output for whole-image and tiled execution at a given precision. Setting `tileOverlap` bypasses automatic switching. Reducing it can change the output near tile boundaries.

`scheduling` controls the pause between GPU submissions. Row strips can share one submission, with an execution target of `targetSubmitMs` per submission. Progress is delivered when the submission that writes an output strip has been queued.

- `'event-loop'` continues on the next macrotask. It minimizes scheduling latency and completes in background tabs.
- `'animation-frame'` schedules at most one submission per display frame. Use it when an interactive renderer shares the GPU. If no frame arrives within 100 ms, the next submission runs anyway.

### Precision

FP16 halves activation and weight storage and is the default where `shader-f16` exists; its speedup depends on the GPU. Use `precision: 'fp32'` when results must not depend on `shader-f16` availability.

### Quality

| Browser `quality` | Native Rust `Quality` | Native C value | Browser behavior |
| --- | --- | --- | --- |
| `'high'` | `Quality::High` | `OIDNW_QUALITY_HIGH` | Default kernel policy. |
| `'balanced'` | `Quality::Balanced` | `OIDNW_QUALITY_BALANCED` | Currently uses the `high` policy. |
| `'fast'` | `Quality::Fast` | `OIDNW_QUALITY_FAST` | Experimental. Uses mixed-precision Winograd on selected FP16 WGSL layers. |

Native `Quality::Fast` selects FP16 matrix accumulation when supported. Browser `fast` needs extra GPU storage for transformed weights, and its effect on output error varies by weights. Explicit `experimental.kernel`, `gemm` or `subgroupMatrix` settings take precedence. FP32 and WebNN use their usual kernels.

Browser `fast` uses separate layer-selection tables for rectangular tiles and row strips. When the automatic switch selects different kernels, the output changes once. The default `high` output is bit-identical across the switch.

For the Large `rt_hdr_calb_cnrm_large` weights in a paired 2000 × 1100 HDR test, switching from default FP16 to `fast` increased the mean normalized RGB error (`avgerror`) against the same FP32 reference from 0.00076 to 0.00124. The maximum absolute error rose from 19.63 to 47.80 in linear HDR units.

The browser Winograd table currently applies to Apple adapters with `shader-f16`, `subgroups` and at least 20 KiB of compute workgroup storage. Each eligible layer has a verified pixel range. For rectangular tiles, count the pixels of the aligned input tile, including overlap and padding. For row strips, count the pixels of the padded network image and check the strip height. Outside the verified area or strip height, the layer uses its original kernel.

| Built-in weights | Aligned input tile pixels | Padded network pixels and strip height |
| --- | --- | --- |
| Small | 235,520–3,686,400 | 2,088,960–3,686,400 pixels with strips of at least 256 rows |
| Standard and Large | 921,600–3,686,400 | — |

The 4K strip path uses the original kernels. On an M4 Max in Chrome 158, enabling Winograd for Small at 3840 × 2160 with 16-row strips moved P95 latency from 348.00 to 422.40 ms in one paired batch and from 452.90 to 242.00 ms in another.

## Inspect and profile

`denoiser.getRuntimeInfo()` returns the resolved configuration, requested quality and last execution statistics:

```ts
{
  gpuEngine: 'wgsl', precision: 'fp16', quality: 'high', model: 'oidn-unet-large-v1',
  inputChannels: 9, aux: true, hdr: true, hdrTransfer: 'pu',
  tiling: 'auto', targetSubmitMs: 16,
  kernel: { configured, gemm, subgroupMatrix, ... },
  dynamicTile: { enabled, currentTileSize, minTileSize, maxTileSize, targetTileTimeMs },
  lastExecution: { tiling, tileCount, tileColumns, tileRows, durationMs, tileTimeMs: { min, median, mean, max }, ... },
  resources: { ... }, activeExecutionCount: 0
}
```

`tiling` is the default from `DenoiserOptions` and may be a `{ tileSize }` object. `dynamicTile` reports the tile controller configured by the deprecated `maxTileSize` and `dynamicTile` options. `lastExecution.tiling` reports the partitioning that ran: `'none'` (one tile), `'tiles'` (rectangular tiles) or `'strips'` (row strips; `tileRows` counts strips). `denoise` returns the same statistics as `stats`.

Per-layer GPU timings need `timestamp-query` on the device and the WGSL engine:

```ts
const { profile } = await denoiser.denoise({ color }, { profile: true });
console.table(profile?.layers); // { id, durationMs }[], summed over all tiles
```

Timings cover the network and exclude image preprocessing, output conversion and CPU waits. Fused layers share one timing entry. A profiled run of an image size without resident row strips uses rectangular tiles.

## Experimental options

These options exist for benchmarking and hardware experiments. They may change or disappear in any release and are not covered by semver. Pass them in `DenoiserOptions.experimental`:

```ts
const denoiser = await loadDenoiser(url, { experimental: { kernel: 'implicit-gemm' } });
```

| `experimental` field | Values | Meaning |
| --- | --- | --- |
| `engine` | `'auto'`, `'wgsl'`, `'webnn'` | `auto` and `wgsl` use the WGSL runtime. `webnn` uses WebNN where the browser provides it. |
| `kernel` | `'auto'`, `'implicit-gemm'`, `'direct'`, `'spatial'`, `'subgroup'`, `'subgroup-matrix'` | Convolution kernel. `auto` selects per layer. `implicit-gemm` forces GEMM for hidden convolutions. `direct` reproduces the 0.4.0 FP16 path. |
| `gemm` | `NativeUNetGemmOptions` | Implicit-GEMM tuning. Passing `gemm` with `kernel: 'auto'` uses GEMM for the hidden convolutions. `{ decoderSubPixel: false }` restores the 0.5.0 FP16 decoder calculation. |
| `subgroupMatrix` | `NativeSubgroupMatrixOptions` | Tuning for `kernel: 'subgroup-matrix'`. See [device requirements](#requirements). Chrome exposes the matrix feature with `--enable-unsafe-webgpu`. |

Field-level documentation is in the type definitions in [`src/nativeUNetCore.ts`](../src/nativeUNetCore.ts).

## New or custom OIDN models

TZA files store tensors but not the graph. The graph lives in a versioned `UNetModelSpec`. Built-in descriptors (`OIDN_UNET_SMALL_SPEC`, `OIDN_UNET_LARGE_SPEC`) cover the current OIDN RT U-Nets and are detected from the tensor names. Tensor layout, dtype, sizes and channel flow are validated before GPU resources are created.

- Same topology and tensor names, different channel widths: works without changes.
- Added or renamed nodes: pass `modelSpec`, or add a built-in descriptor (see [development guide](development.md#updating-to-a-new-oidn-model)).

```ts
const denoiser = await loadDenoiser(url, { hdr: true, modelSpec: myModelSpec });
```

## Low-level exports

Tools, benchmarks and custom pipelines import building blocks from `oidn-webgpu/advanced`:

```ts
import { parseTZA, detectUNetModelSpec, validateUNetModel } from 'oidn-webgpu/advanced';
```

| Area | Exports |
| --- | --- |
| Weights and models | `parseTZA`, `detectUNetModelSpec`, `validateUNetModel`, `OIDN_UNET_SMALL_SPEC`, `OIDN_UNET_LARGE_SPEC`, `UNetModelSpec`, `UNetModelGraph`, `ModelNodeSpec`, `ValidatedUNetModel` |
| Graph planning | `optimizeModelGraph`, `planModelExecution` and their types |
| Tile planning | `planTileGrid`, `TilePlan`, `PlannedTile`, `TileRect` |
| Executors | `NativeUNetExecutor`, `resolveNativeUNetPrecision`, `selectSubgroupMatrixConfig`, `WebNNUNetExecutor` and their option types |

The main entry point still re-exports these names; those re-exports are deprecated.

## Deprecated APIs

Every form below keeps working in 0.7.x without warnings.

| Deprecated | Replacement |
| --- | --- |
| `denoiser.tileExecute({ color, albedo, normal, done, error, progress, ...options })`, which returns an abort function | `await denoiser.denoise({ color, albedo, normal }, { signal, progress, ...options })`. `done(output)` becomes the resolved `output`; `error(reason)` becomes a rejection; the abort function becomes an `AbortController`. `tileExecute` keeps its callback contract: input validation errors throw synchronously, every run ends with exactly one `done` or `error` call unless aborted, and nothing is called after the abort. |
| `wholeImage: true` / `false` (`tileExecute`, `prepareForImage`) | `tiling: 'none'` / `'tiles'`. `tiling` takes precedence. |
| `initUNetFromURL(url, ...)` and `initUNetFromBuffer(buffer, ...)` | `loadDenoiser(source, { device, ...options })`. Both wrappers accept `(source, options)` and the older `(source, { device }, options)`; a third argument selects the older form. Unlike `loadDenoiser`, `initUNetFromURL` does not reject on a non-OK HTTP status. |
| `UNet` class | `Denoiser`. Both names refer to the same class, so `instanceof` works with either. |
| `UNetOptions`, `UNetExecutionStats`, `UNetEngineSetting` types | `DenoiserOptions`, `DenoiseStats`, `EngineSetting`. |
| `aux` that only restates the weights | Omit it; it is inferred. |
| Top-level `engine`, `kernel`, `gemm`, `subgroupMatrix` | `experimental: { engine, kernel, gemm, subgroupMatrix }`. A field in `experimental` wins over the top-level one. |
| `maxTileSize: N` with `dynamicTile: false` | `tiling: { tileSize: N }`. |
| `maxTileSize` used to opt out of row strips | `tiling: 'tiles'`. Adaptive `'tiles'` caps the edge at 512 pixels. |
| `maxTileSize` and `dynamicTile` in general | When `tiling` is not given, both keep their behavior: `maxTileSize` disables row strips and automatic larger tiles and caps adaptive tiles; `dynamicTile: false` fixes the tile size at `maxTileSize` (default 512). An explicit `tiling`, as the default or per call, takes precedence over both. `dynamicTile: true` can be removed. |
| `dynamicTile: { initialTileSize, minTileSize, adjustmentStep, targetTileTimeMs }` | `targetSubmitMs` for the time target; `tiling: { tileSize }` for fixed sizes. The fields keep tuning adaptive tiles, also under an explicit `tiling`; `targetTileTimeMs` applies when `targetSubmitMs` is not set. |
| `denoiser.profileNextExecution()` and `denoiser.getLastExecutionProfile()` | `denoise(..., { profile: true })` and the result's `profile`. `profileNextExecution()` also applies to the next `denoise` call, but only `profile: true` puts the profile in the result. |
| Low-level names from `oidn-webgpu` | The same names from `oidn-webgpu/advanced`; see [Low-level exports](#low-level-exports). |
