# Browser guide

API guide for the npm package `oidn-webgpu`. Sources of truth: [`src/main.ts`](../src/main.ts) (exports, `loadDenoiser`), [`src/UNet.ts`](../src/UNet.ts) (`Denoiser`, `DenoiserOptions`, `denoise`) and [`src/advanced.ts`](../src/advanced.ts) (`oidn-webgpu/advanced`). Upgrading from 0.6: see [Migrate from 0.6 to 0.7](migration-0.7.md).

- [Minimal API](#minimal-api)
- [Requirements](#requirements)
- [Load a model](#load-a-model)
- [Input formats](#input-formats)
- [Run: `denoise`](#run-denoise)
- [Recipes](#recipes)
- [OIDN 3 Viewport](#oidn-3-viewport)
- [Performance](#performance)
- [Inspect and profile](#inspect-and-profile)
- [Experimental options](#experimental-options)
- [New or custom OIDN models](#new-or-custom-oidn-models)
- [Low-level exports](#low-level-exports)
- [Deprecated APIs](#deprecated-apis)

## Minimal API

Most applications need only these calls:

| Call | Returns | Purpose |
| --- | --- | --- |
| `loadDenoiser(source, options?)` | `Promise<Denoiser>` | Load and validate weights, compile shape-independent shaders. See [Load a model](#load-a-model). |
| `denoiser.prepareForImage(width, height, options?)` | `Promise<void>` | Optional. Compile and allocate for one image size before its first frame. See [Warm up](#warm-up). |
| `denoiser.denoise(inputs, options?)` | `Promise<{ output, stats, profile? }>` | Denoise one image. See [Run: `denoise`](#run-denoise). |
| `denoiser.dispose()` | `void` | Release the denoiser's GPU resources. The `GPUDevice` is not destroyed. |

Everything else is optional tuning, inspection or [low-level](#low-level-exports).

## Requirements

- A browser with WebGPU.
- Optional device features, used when enabled on the `GPUDevice`:

  | Feature | Effect |
  | --- | --- |
  | `shader-f16` | FP16 activations and weights (default when present) |
  | `timestamp-query` | Per-layer GPU profiling |
  | `subgroups` | Faster kernels for selected layers of OIDN Small and Standard FP16 weights; required for their [row strips](#sharing-the-gpu) |
  | `chromium-experimental-subgroup-matrix` | Enables `experimental.kernel: 'subgroup-matrix'` together with `subgroups` |

Without a `device`, the library requests a high-performance adapter, every feature above that the adapter supports, and the adapter's buffer and workgroup limits. With your own `device`, request these features and limits when you create it; WebGPU cannot enable them later.

## Load a model

```ts
loadDenoiser(source: string | URL | ArrayBuffer | Uint8Array, options?: DenoiserOptions): Promise<Denoiser>
```

- A string or `URL` is fetched; a non-OK HTTP status rejects.
- The promise resolves after the TZA file is validated. For OIDN 2, it also compiles shape-independent shaders.
- It rejects for an `aux` value that does not match the weights and for weights that fail validation.
- Use this loader for OIDN 2 and OIDN 3 Spatial weights. Use `loadTemporalDenoiser` for OIDN 3 Temporal weights. Pick the weights file with the [table in the README](../README.md#choose-weights).

`DenoiserOptions` for OIDN 2. Spatial options are in [OIDN 3 Viewport](#oidn-3-viewport).

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `device` | `GPUDevice` | requested by the library | Device to run on; see [Requirements](#requirements). |
| `hdr` | `boolean` | `false` | Color is linear HDR. Must match the weights; the file does not record it. |
| `hdrTransfer` | `'pu' \| 'log'` | `'pu'` | `'log'` for RTLightmap weights. Ignored for LDR. |
| `precision` | `'auto' \| 'fp16' \| 'fp32'` | `'auto'` | `'auto'` uses FP16 when the device has `shader-f16`; `'fp16'` throws without it. See [Precision](#precision). |
| `targetSubmitMs` | `number` | `16` | GPU time to aim for per submission of a `'responsive'` call, in milliseconds; see [Sharing the GPU](#sharing-the-gpu). |
| `modelSpec` | `UNetModelSpec` | detected | Graph for weights that no built-in descriptor matches; see [New or custom OIDN models](#new-or-custom-oidn-models). |
| `experimental` | `ExperimentalOptions` | `{}` | Not covered by semver; see [Experimental options](#experimental-options). |

Whether the model reads albedo and normal images (`aux`) is inferred from the weights: 9 input channels read them, 3 do not.

## Input formats

For OIDN 2, all images are RGBA, row-major, top row first, with the same width and height. `albedo` and `normal` are required exactly when the model reads auxiliary images (`aux`).

| Input | CPU, LDR weights | CPU, HDR weights | GPU, any weights |
| --- | --- | --- | --- |
| `color` | `ImageData` | `{ data: Float32Array, width, height }`, linear, nonnegative | `{ data: GPUBuffer \| GPUTexture, width, height }` |
| `albedo`, `normal` | `ImageData` or `{ data: Float32Array, width, height }` | same as CPU LDR | `{ data: GPUBuffer \| GPUTexture, width, height }` |
| `output` | New `ImageData`; alpha 255 | New `{ data: Float32Array, width, height }`; alpha 1 | `{ data: GPUBuffer, width, height }`, RGBA f32, owned by the denoiser; alpha copied from `color` |

Value contract:

- CPU 8-bit values are divided by 255. Float32 albedo and normal values are used directly; each guide can independently be 8-bit or float.
- Albedo is linear RGB in [0, 1]. Normals use [0, 1] encoding (`n * 0.5 + 0.5`) on CPU and GPU. OIDN and the [native API](../native/README.md#image-contract) take signed [-1, 1] normals instead.
- GPU LDR color is in [0, 1]. HDR color is multiplied by `inputScale` before the HDR transfer, and the output is divided by it. The default is the full image's average log luminance scale for CPU input and 1 for GPU input; pass `inputScale` to `denoise` when GPU values are far from 1 (for example the inverse of the exposure).
- Inputs are sanitized like OIDN: NaN becomes 0, color is clamped to [0, 1] (LDR) or [0, FLT_MAX] after scaling (HDR), and albedo and normals to [0, 1]. The network output is sanitized the same way before the inverse transfer, so output is never NaN or negative and LDR output is at most 1. Extreme HDR input (for example +inf) can still produce +inf output.

GPU input contract:

- A `GPUBuffer` holds tightly packed `vec4<f32>` pixels (16 bytes per pixel) and needs `GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC`. The library picks the whole image, row strips or rectangular tiles at run time, and the multi-part routes copy the color buffer, so both flags are needed in every case.
- A `GPUTexture` is read with `textureLoad` from a float `texture_2d`. Texture inputs never use row strips.
- Output lifetime: `output.data` stays valid until the next `denoise` of the same denoiser replaces it, or until `dispose()`. Copy it if you need it longer. CPU outputs are new objects that the caller owns.

## Run: `denoise`

```ts
const { output, stats, profile } = await denoiser.denoise({ color, albedo, normal }, options);
```

`options` (`DenoiseOptions`):

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `signal` | `AbortSignal` | none | Cancels the run; see the contract below. |
| `priority` | `'responsive' \| 'throughput'` | `'responsive'` | Whether the call yields the GPU between parts; see [Sharing the GPU](#sharing-the-gpu). |
| `scheduling` | `'event-loop' \| 'animation-frame'` | `'event-loop'` | How JavaScript yields between GPU submissions; see [Sharing the GPU](#sharing-the-gpu). |
| `progress({ output, region, data, index, count })` | callback, may return a promise | none | Called after each part is submitted on the GPU or written on the CPU. See [Progress](#progress). |
| `inputScale` | `number` | CPU: average log luminance scale; GPU: `1` | HDR only: multiplies color before the HDR transfer and divides the output by it. Must lie in [2⁻¹²⁶, 2¹²⁶], the f32 range in which WGSL guarantees division accuracy. Ignored for LDR weights. |
| `denoiseAlpha` | `boolean` | `false` | GPU input only: denoise the alpha channel and pass RGB through. |
| `profile` | `boolean` | `false` | Return per-layer GPU timings; see [Inspect and profile](#inspect-and-profile). |

The promise resolves to:

| Field | Type | Meaning |
| --- | --- | --- |
| `output` | see [Input formats](#input-formats) | Full denoised image: same type as CPU `color`, or `{ data: GPUBuffer, width, height }` for GPU input. |
| `stats` | `DenoiseStats` | `{ route, parts, durationMs, submitMs }` of this run; see below. |
| `profile` | `{ totalMs, layers: { id, durationMs }[] }` | Present only with `profile: true` on a device with `timestamp-query` and the WGSL engine. |

`stats` (`DenoiseStats`):

| Field | Type | Meaning |
| --- | --- | --- |
| `route` | `'whole' \| 'strips' \| 'tiles'` | The route that ran: the whole image as one tile, row strips, or rectangular tiles. |
| `parts` | `number` | Number of tiles or strips; 1 for `'whole'`. |
| `durationMs` | `number` | Wall time from the call to completion, in milliseconds. |
| `submitMs` | `{ min, median, mean, max }` | Time per submission in milliseconds, from encoding to queue completion. It includes CPU encoding and waits behind earlier queued work, so it can exceed GPU execution time; use `profile: true` for GPU time. |

The grid of the last run is in [`getRuntimeInfo().lastExecution`](#inspect-and-profile).

### Progress

`progress` receives one object per part:

| Field | Type | Meaning |
| --- | --- | --- |
| `output` | same as the resolved `output` | The whole output. Parts not reported yet are zero for CPU input, a new image per call, and hold the input color for GPU input. |
| `region` | `{ x, y, width, height }` | Output rectangle this part wrote, in pixels. |
| `data` | CPU: same type as `color`; GPU: `undefined` | The pixels of `region`. |
| `index` | `number` | Zero-based index of the part. |
| `count` | `number` | Number of parts of the call. |

Contract:

- Errors: `denoise` never throws synchronously; every failure rejects the promise.
  - Input validation errors (missing or unexpected `albedo`/`normal`, CPU color and guides of different sizes, an unsupported `priority`, an `inputScale` outside [2⁻¹²⁶, 2¹²⁶]) reject before any GPU work.
  - GPU errors, device loss and exceptions thrown by `progress` reject.
  - WebGPU validation and out-of-memory errors raised while the run encodes and submits its work (for example, an input buffer without `STORAGE` usage) reject with the `GPUError` when the run completes.
- Abort:
  - Aborting `signal` rejects with a `DOMException` named `AbortError`, whatever reason was passed to `abort()`.
  - An already-aborted signal rejects without submitting work.
  - After an abort, `progress` is not called again. A tile that was already submitted may still finish on the GPU.
- Concurrency: at most one denoising part is in flight on the GPU. To restart with new input, abort the previous run first.
- Chaining GPU work: for a display or upscaling pass on the same GPU queue, submit the pass from `progress`. The final part is submitted when `index === count - 1`.

Canonical run with cancellation:

```ts
let controller: AbortController | undefined;

async function run(color: ImageData) {
  controller?.abort(); // cancel the previous frame
  controller = new AbortController();
  try {
    const { output } = await denoiser.denoise({ color }, { signal: controller.signal });
    ctx.putImageData(output, 0, 0);
  } catch (error) {
    if ((error as DOMException).name !== 'AbortError') throw error;
  }
}
```

## Recipes

### HDR color with auxiliary images

```ts
const denoiser = await loadDenoiser('/weights/rt_hdr_alb_nrm.tza', { hdr: true });

const { output } = await denoiser.denoise({
  color: { data: colorF32, width, height }, // Float32Array RGBA, linear
  albedo: new ImageData(albedoU8, width, height), // 8-bit RGBA
  normal: new ImageData(normalU8, width, height) // 8-bit RGBA, [0, 1]-encoded
});
// output.data is a Float32Array RGBA
```

### GPU pipeline with a shared device

Keep data on the GPU when your renderer is already WebGPU. Request the optional features when you create the device.

```ts
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
const requiredFeatures = (['shader-f16', 'subgroups', 'timestamp-query'] as const).filter((f) =>
  adapter!.features.has(f)
);
const device = await adapter!.requestDevice({ requiredFeatures });

const denoiser = await loadDenoiser('/weights/rt_hdr_calb_cnrm.tza', { device, hdr: true });
await denoiser.prepareForImage(width, height); // during your loading state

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
// output.data: GPUBuffer, RGBA f32, valid until the next denoise call or dispose()
```

See [`examples/gpu.ts`](../examples/gpu.ts) for a complete page.

### RTLightmap weights

```ts
const lightmap = await loadDenoiser('/weights/rtlightmap_hdr.tza', {
  hdr: true,
  hdrTransfer: 'log' // y -> log(1 + y) / log(65505), inverted on output
});
```

## OIDN 3 Viewport

Load the [Spatial weights](../README.md#oidn-3-viewport) with `loadDenoiser`. The same `Denoiser` type provides `denoise({ color, albedo, normal }, options)`, `prepareForImage`, `getRuntimeInfo` and `dispose`. Spatial requires both guides, uses linear color with automatic exposure, and produces an image of the input size.

```ts
import { loadDenoiser } from 'oidn-webgpu';

const spatial = await loadDenoiser('/models/rtvsd_col_alb_nrm_i8.tza', { device });
const { output } = await spatial.denoise({ color, albedo, normal }, { priority: 'throughput' });
```

Load Temporal weights with `loadTemporalDenoiser`. Its returned `TemporalDenoiser` maintains history across calls and supports simultaneous denoising and upscaling.

```ts
import { loadTemporalDenoiser } from 'oidn-webgpu';

const temporal = await loadTemporalDenoiser('/models/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza', {
  device,
  priority: 'throughput'
});
const width = 1280, height = 720;
const rgb = (data: GPUBuffer) => ({ data, width, height, channels: 3 });
const scalar = (data: GPUBuffer) => ({ data, width, height, channels: 1 });

await temporal.prepareForImage(width, height, { upscale: { width: 1920, height: 1080 } });
const { output, stats } = await temporal.denoise({
  color: colorTexture,
  diffuseAlbedo: rgb(diffuseBuffer),
  specularAlbedo: rgb(specularBuffer),
  normal: rgb(normalBuffer),
  roughness: scalar(roughnessBuffer),
  depth: scalar(depthBuffer),
  motion: rgb(motionBuffer)
}, { jitter: [0.25, -0.125], output: outputTexture });
// output is outputTexture (1920 × 1080)
```

The loaders validate the known model structure from the weights and reject weights for the wrong loader. For custom OIDN 2 U-Nets, continue to pass `modelSpec` to `loadDenoiser`.

### Image and output contract

- Each input is a `GPUTexture` or a descriptor `{ data, width, height, channels?, format?, rowStride?, offset? }`. The color determines the input size. All guides must have the same size.
- `data` accepts a `Float32Array`, a `Uint16Array` of binary16 bits, a `GPUBuffer` or a `GPUTexture`. `format` defaults to `'float16'` for binary16 host arrays and 16-bit float textures, and `'float32'` otherwise. `rowStride` and `offset` are in bytes. The stride defaults to the packed row size rounded up to four bytes and must be a multiple of four. GPU buffers require `STORAGE` usage and a storage-aligned offset. Host offsets must be a multiple of four bytes, and arrays include row padding.
- Color and buffer/host output have the same 1–4 channels, with a fourth channel filtered alongside RGB. An RGBA output texture repeats the last color channel if fewer than three are supplied and sets alpha to 1 unless color has four channels. The default is RGBA for buffer and host color. Albedo has 1–3 channels in [0, 1], extended by repeating the last channel if needed. Normals are three signed components in [−1, 1]. Roughness and depth have one channel. Motion has three channels. For Spatial, RGBA color and guides from the existing `Denoiser` API are also accepted, with the RGB components of the guides used. Specify `channels` for packed RGB or padded guides.
- Input textures need `TEXTURE_BINDING` usage and one sample. Output textures need one sample, format `rgba32float` or `rgba16float`, and `STORAGE_BINDING` or `COPY_DST` usage. With GPU inputs and outputs, conversion and inference stay on the GPU.
- `output` in the second argument accepts a texture or descriptor for a caller-owned destination and is returned by reference. If omitted, GPU color returns a library-owned `{ data: GPUBuffer, width, height, channels, format, rowStride }`. The buffer is reused on the next compatible run and released on a layout change or `dispose()`. CPU color returns a new host descriptor. Spatial also accepts and returns `ImageData` for the existing 8-bit image interface. Use an explicit destination to control ownership or to read back GPU input into a host array.
- Temporal output can be 1× through 3× per axis. `upscale` accepts a number (dimensions rounded to the nearest integer) or `{ width, height }` for exact output dimensions. If omitted, the destination size determines the upscale. Without a destination or upscale, output matches the input. Explicit dimensions must agree with the destination. Exact dimensions allow the input size to be rounded down when rendering at one third of the output size.

### History and preparation

- Await each `denoise` call before starting another on the same instance or reusing its buffers. `prepareForImage(width, height, { upscale?, pixels? })` is optional. The default layout is RGBA float32 color, RGB float32 guides and single-channel float32 scalars. It prewarms the matching workspace and pipelines without advancing history. Use `pixels`, a map from role to `{ channels, format?, rowStride? }`, to prepare different layouts. Preparing or switching layouts can temporarily hold additional workspace memory.
- Input size, output size or image layout changes automatically select a new workspace with empty history. Weight and pipeline caches are reused. After preparing and running once, resizing with unchanged image formats and channels requires no new pipelines.
- Call `temporal.reset()` after camera cuts or when motion refers to a skipped frame. For independent histories (for example multiple cameras), `const other = temporal.createInstance()` creates a denoiser with empty history, sharing weights and pipelines on the same device. Each instance has its own workspace and history and can be disposed independently.
- A cancelled frame rejects with `AbortError` and leaves the last committed history intact. Treat the cancelled output as invalid. On device loss, create a denoiser on the replacement device.
- `getRuntimeInfo()` reports configuration, resources and the last execution. Temporal also reports the current workspace memory estimate. Resource and pipeline counts cover all instances sharing the model. Call `dispose()` on each instance when finished.

### Options

Loader options for Temporal and Spatial

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `device` | `GPUDevice` | Requested by the library | Share your renderer's GPU device |
| `priority` | `'responsive' \| 'throughput'` | `'responsive'` | Temporal loader or per-call option for either model. Calls inherit the loader priority for Temporal. Responsive yields between batches, throughput submits the frame together |
| `targetSubmitMs` | positive number | `12` | Target duration in milliseconds for responsive batches |
| `maxMemoryBytes` | positive number | Device limits | Cap planned memory for weights, workspace and history. With automatic `shader-f16`, setting a cap can increase initial preparation time to reduce tiling |
| `tileSize` | `[width, height]` | Automatic | Maximum output region size in multiples of 32 pixels |
| `dot` | `'unpack' \| 'packed' \| 'matrix'` | Automatic | The default prefers subgroup matrices with float32 accumulation, then `shader-f16`, then `'unpack'`. Explicit `'matrix'` requires compatible subgroup matrices. `'unpack'` and `'packed'` reduce weight memory at a possible cost in frame time |

Frame options for `denoise`

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `output` | Image descriptor or `GPUTexture` | Inferred | Destination and its dimensions |
| `upscale` | number or `{ width, height }` | Output size or 1× | Temporal output size |
| `jitter` | `[x, y]` | `[0, 0]` | Rasterizer offset in input pixels, each component in [−0.5, 0.5] |
| `motionScale` | `[x, y]` | `[1, 1]` | Multiply motion XY componentwise |
| `depth` | `{ mode: 'linear' }` or `{ mode: 'forward-z' \| 'reverse-z', near, far }` | Linear | Depth interpretation for Temporal. Hardware depth requires `0 < near < far`, where `far` may be `Infinity` |
| `exposure` or `exposureView` | positive number or single-value image descriptor | Automatic | Exposure for model input. Automatic exposure estimates once per frame and smooths consecutive estimates in Temporal. Output stays in input radiance units. Spatial also accepts `inputScale` |
| `frameId`, `previousFrameId` | nonnegative safe integers | Omitted | Check that motion points to the last successful frame |
| `reset` | boolean | `false` | Run this frame without history |
| `signal` | `AbortSignal` | Omitted | Cancel pending work |
| `profile` | boolean | `false` | Return compute-pass times in `gpuSubmitMs` when the device provides timestamps |

Motion XY points from the current pixel to the previous frame in input pixels, with positive X right and positive Y down. Motion Z is previous minus current linear depth. Supply XY motion without the jitter delta and pass the rasterizer's actual jitter using the same axes. Sky depth can be represented by infinity in linear depth mode.

`denoise` returns `{ output, stats }`, with additional `memory`, `submits` and optional `gpuSubmitMs` for Viewport descriptor calls. `stats` reports route, part count and timings as for OIDN 2. Tiling can reduce workspace memory and add work where regions overlap. Full input, output and history surfaces must fit GPU storage binding limits. Host arrays and texture inputs can require staging buffers.

## Performance

The following routing and tuning options apply to OIDN 2. See [Viewport history and preparation](#history-and-preparation) for OIDN 3.

### Warm up

```ts
prepareForImage(width: number, height: number, options?: { priority?: 'responsive' | 'throughput' }): Promise<void>
```

Shape-specific pipelines and buffers are created the first time an image size is seen, so the first frame of a new size is slower: with default options, row-strip shader compilation took about 140–170 ms on an NVIDIA RTX 4060 Laptop GPU. Call `prepareForImage` while a loading state is visible:

```ts
await denoiser.prepareForImage(width, height); // 'responsive' calls
await denoiser.prepareForImage(width, height, { priority: 'throughput' }); // 'throughput' calls
```

- Pass the `priority` you will pass to `denoise`.
- With `'responsive'` and a multi-tile image, it prepares the row strips that FP16 `GPUBuffer` inputs use.
- It never invalidates the buffers or `output.data` of a running or completed `denoise` call. The next `denoise` of the prepared size takes over the prepared resources.
- Calls are safe to overlap; only the most recently prepared size stays allocated ahead.
- Automatic larger rectangular tiles may still allocate buffers later.

### Sharing the GPU

Three settings decide how a call shares the GPU with your renderer:

| Setting | Where | Default | Decides |
| --- | --- | --- | --- |
| `priority` | `denoise`, `prepareForImage` | `'responsive'` | Whether to yield the GPU between parts. |
| `targetSubmitMs` | `DenoiserOptions` | `16` | How long each submission of a `'responsive'` call takes, in milliseconds of GPU time. |
| `scheduling` | `denoise` | `'event-loop'` | How JavaScript waits between submissions. |

`priority`:

| Value | Behavior | `stats.route` |
| --- | --- | --- |
| `'responsive'` | Splits the image into parts of about `targetSubmitMs` each and yields between submissions; see below. | `'whole'`, `'strips'` or `'tiles'` |
| `'throughput'` | Submits the whole image at once when it fits the device's buffer and dispatch limits, which can occupy the GPU for the whole call; otherwise behaves like `'responsive'`. Slightly faster than strips. | `'whole'`, or what `'responsive'` ran |

What `'responsive'` runs:

- **The whole image** when it fits one initial tile (432 px).
- **Row strips** for a larger image when all of these hold: built-in weights, FP16, `GPUBuffer` inputs, default [experimental options](#experimental-options), `subgroups` on the device for Small and Standard weights, and a strip layout that fits the device limits and the library's fixed 448 MiB buffer budget. Strips run from the first frame and recompute almost no overlap. When the strips of the full width exceed the budget or a device limit, the image is split into up to four columns, each run as strips through its own window, which recompute only a 96–112 px context at each seam. Several strips can share one submission of about `targetSubmitMs`. Budget separately for your own input buffers.
- **Rectangular tiles** otherwise, including for `GPUTexture` and CPU input and for profiled runs. Their edge adapts between 256 and 512 pixels toward `targetSubmitMs`, and after the first frames they may grow to larger tiles of up to 256 MiB of library buffers.

Approximate largest 16:9 sizes that still run as strips:

| Built-in weights | Default WebGPU limits | Sufficient device limits |
| --- | ---: | ---: |
| Standard (`rt_hdr`, `rt_ldr`, `rt_hdr_alb_nrm`, `rt_ldr_alb_nrm`, `rt_hdr_calb_cnrm`) | 3856 × 2169 | 4944 × 2781 |
| Small (`rt_hdr_alb_nrm_small`) | 3856 × 2169 | 5472 × 3078 |
| Large (`rt_hdr_calb_cnrm_large`) | 3856 × 2169 | 4192 × 2358 |

With default limits, the 128 MiB storage binding of the RGBA32F output sets the bound for all weights. 3840 × 2160 runs as strips with every built-in weight under both limit sets.

The default WGSL kernels produce the same output for the whole image, strips and rectangular tiles at a given precision, so `priority` changes timing, not output.

`scheduling`:

- `'event-loop'` continues on the next macrotask. It has the lowest latency and completes in background tabs.
- `'animation-frame'` makes at most one submission per display frame. Use it when an interactive renderer shares the GPU. If no frame arrives within 100 ms, the next submission runs anyway.

### Precision

FP16 halves activation and weight storage and is the default where `shader-f16` exists; its speedup depends on the GPU. FP16 output differs slightly from FP32. Use `precision: 'fp32'` when results must not depend on `shader-f16` availability.

## Inspect and profile

`denoiser.getRuntimeInfo()` returns the resolved configuration, the last run and GPU resources:

```ts
{
  configuredEngine: 'auto', gpuEngine: 'wgsl', precision: 'fp16',
  model: 'oidn-unet-large-v1', modelFamily, inputChannels: 9, aux: true, hdr: true, hdrTransfer: 'pu',
  targetSubmitMs: 16,
  lastExecution: {
    route, parts, durationMs, submitMs: { min, median, mean, max },
    width, height, columns, rows, overlap, inputPixelCount, inputShapeCount
  },
  resources: { ... }, activeExecutionCount: 0,
  debug: {
    kernel: { configured, gemm, subgroupMatrix, ... },
    tileController: { enabled, currentTileSize, minTileSize, maxTileSize, targetTileTimeMs }
  }
}
```

- `lastExecution` extends the `stats` of the last completed run with its grid. For tiles, `columns` × `rows` is the grid. For strips, `columns` counts column windows (usually 1), `rows` counts strips per column and `overlap` is the column seam context, 0 for one column. For `'whole'` and `'tiles'`, `overlap` is the model's tile overlap, even with one tile. The 0.6 names `tileColumns`, `tileRows` and `tileOverlap` remain as deprecated aliases.
- `debug` holds diagnostics that may change in any release: the kernel configuration, the WebNN support report (`debug.webnn`) and the rectangular tile controller.
- Fields that 0.6 exposed stay readable and are deprecated: `kernel`, `webnn` and `dynamicTile` mirror `debug.kernel`, `debug.webnn` and `debug.tileController`, and `lastExecution.tileCount` and `lastExecution.tileTimeMs` mirror `parts` and `submitMs`.

Per-layer GPU timings need `timestamp-query` on the device and the WGSL engine:

```ts
const { profile } = await denoiser.denoise({ color }, { profile: true });
console.table(profile?.layers); // { id, durationMs }[], summed over all tiles
```

Timings cover the network and exclude image preprocessing, output conversion and CPU waits. Fused layers share one entry. A profiled run of a size without allocated row strips uses rectangular tiles.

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
| `subgroupMatrix` | `NativeSubgroupMatrixOptions` | Tuning for `kernel: 'subgroup-matrix'`. See [Requirements](#requirements). Chrome exposes the matrix feature with `--enable-unsafe-webgpu`. |

The WebNN engine, a `kernel` other than `'auto'`, and any `gemm` or `subgroupMatrix` value disable row strips. Field-level documentation is in the type definitions in [`src/nativeUNetCore.ts`](../src/nativeUNetCore.ts).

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

These APIs follow semver but change more often than the main entry point.

## Deprecated APIs

`tileExecute`, `initUNetFromURL` / `initUNetFromBuffer`, the `UNet` names, `wholeImage`, an explicit `aux`, top-level experimental options, `profileNextExecution` / `getLastExecutionProfile` and low-level imports from the main entry keep working. `maxTileSize`, `dynamicTile` and `tileOverlap` are accepted and have no effect. Each deprecated option or call logs one `console.warn` per page that names the replacement. Replacements are in [Migrate from 0.6 to 0.7](migration-0.7.md#deprecated-forms).
