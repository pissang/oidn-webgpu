/// <reference types="@webgpu/types" />
// Compiled by types.test.mjs against the built declarations in lib/. The
// package entry points resolve through the package's own exports map.
import {
  Denoiser,
  initUNetFromBuffer,
  initUNetFromURL,
  loadDenoiser,
  NativeUNetExecutor as DeprecatedExecutor,
  UNet,
  type DenoiseExecutionInfo,
  type DenoiseResult,
  type DenoiseRoute,
  type DenoiseStats,
  type DenoiserOptions,
  type DenoiserRuntimeInfo,
  type EngineSetting,
  type NativeUNetExecutionProfile,
  type Priority,
  type UNetEngineSetting,
  type UNetExecutionStats,
  type UNetOptions,
  type ValidatedUNetModel as DeprecatedModel
} from 'oidn-webgpu';
import {
  NativeUNetExecutor,
  OIDN_UNET_SMALL_SPEC,
  parseTZA,
  planTileGrid,
  resolveNativeUNetPrecision,
  selectSubgroupMatrixConfig,
  type NativeSubgroupMatrixConfig,
  type NativeUNetKernel,
  type NativeUNetPrecision,
  type TilePlan,
  type ValidatedUNetModel
} from 'oidn-webgpu/advanced';
import { initUNetFromURL as initFromLib } from '../../lib/main.js';

declare const device: GPUDevice;
declare const model: ValidatedUNetModel;
declare const color: GPUBuffer;
declare const tza: ArrayBuffer;

const executor = new NativeUNetExecutor(device, model, { kernel: 'auto' });
const kernelLabels = {
  direct: 'Direct',
  'implicit-gemm': 'GEMM',
  spatial: 'Spatial',
  subgroup: 'Subgroup',
  'subgroup-matrix': 'Subgroup matrix'
} satisfies Record<NativeUNetKernel, string>;
executor.usedKernels.forEach((kernel) => kernelLabels[kernel]);
const output: GPUBuffer = executor.execute([color], 64, 64);
const precision: NativeUNetPrecision = resolveNativeUNetPrecision(device, 'auto');
const matrix: NativeSubgroupMatrixConfig | undefined = selectSubgroupMatrixConfig(device);
const plan: TilePlan = planTileGrid(64, 64, 32, 16);
void parseTZA;
void OIDN_UNET_SMALL_SPEC;

// Deprecated main-entry re-exports keep their value and type meanings.
const deprecatedExecutor: DeprecatedExecutor = new DeprecatedExecutor(device, model as DeprecatedModel);

// Init: loadDenoiser, deprecated wrappers in both forms, and the lib path.
const options: DenoiserOptions = {
  device,
  hdr: true,
  targetSubmitMs: 16,
  experimental: { engine: 'wgsl', kernel: 'auto' }
};
const unet: Promise<Denoiser> = loadDenoiser('weights.tza', options);
void loadDenoiser(new URL('https://example.test/weights.tza'));
void loadDenoiser(tza, { device });
void loadDenoiser(new Uint8Array(tza));
const legacy: Promise<UNet> = initUNetFromURL('weights.tza', { device }, { hdr: true });
const legacyTwo: Promise<Denoiser> = initUNetFromURL('weights.tza', { device, hdr: true });
const legacyUndefined = initUNetFromBuffer(tza, undefined, { hdr: true });
const fromLib = initFromLib('weights.tza', { device });
// Deprecated aliases name the same class and option types.
const sameClass: typeof Denoiser = UNet;
const asDenoiser: Denoiser = null as unknown as UNet;
const legacyOptions: UNetOptions = options;
const engineSetting: EngineSetting = 'wgsl';
const legacyEngine: UNetEngineSetting = engineSetting;
// 0.7.0 options stay declared as deprecated.
void loadDenoiser(tza, { device, tiling: 'none' });
void loadDenoiser(tza, { device, quality: 'high' });
// @ts-expect-error priority is per call.
void loadDenoiser(tza, { device, priority: 'throughput' });
// Deprecated 0.6 options still type-check.
void loadDenoiser(tza, { device, aux: true, maxTileSize: 256, dynamicTile: false, engine: 'wgsl' });
// @ts-expect-error Unknown experimental engine.
void loadDenoiser(tza, { experimental: { engine: 'cpu' } });
// @ts-expect-error Weights are a URL, a string or bytes.
void loadDenoiser(new Blob());
// @ts-expect-error The old form's backend argument needs a device.
initUNetFromBuffer(tza, {}, {});

async function denoiseWithFloatGuides() {
  const denoiser = await unet;
  const info: DenoiserRuntimeInfo = denoiser.getRuntimeInfo();
  const targetSubmitMs: number = info.targetSubmitMs;
  const tileSize: number = info.debug.tileController.currentTileSize;
  // 0.6 paths stay readable.
  const legacyTileSize: number = info.dynamicTile.currentTileSize;
  const legacyKernel = info.kernel?.configured;
  const floatImage = { data: new Float32Array(64 * 64 * 4), width: 64, height: 64 };
  const byteImage = new ImageData(64, 64);

  const cpu = await denoiser.denoise({ color: floatImage, albedo: floatImage, normal: byteImage }, { inputScale: 2 });
  const floatOutput: Float32Array = cpu.output.data;
  const stats: DenoiseStats = cpu.stats;
  const route: DenoiseRoute = stats.route;
  const parts: number = stats.parts;
  const median: number = stats.submitMs.median;
  // @ts-expect-error The grid is in getRuntimeInfo().lastExecution.
  void stats.tileColumns;
  const priority: Priority = 'throughput';
  const ldr = await denoiser.denoise({ color: byteImage }, {
    signal: new AbortController().signal,
    priority,
    scheduling: 'animation-frame',
    progress({ output: outputImage, region, data, index, count }) {
      const image: ImageData = outputImage;
      const pixels: ImageData | undefined = data;
      void [image, pixels, region.x, region.width, index, count];
    }
  });
  const imageOutput: ImageData = ldr.output;
  const gpu: DenoiseResult<{ data: GPUBuffer; width: number; height: number }> =
    await denoiser.denoise({ color: { data: color, width: 64, height: 64 } }, {
      profile: true, denoiseAlpha: true,
      progress({ data }) {
        const none: undefined = data;
        void none;
      }
    });
  const gpuOutput: GPUBuffer = gpu.output.data;
  const profile: NativeUNetExecutionProfile | undefined = gpu.profile;
  // @ts-expect-error GPU output is a buffer, not CPU pixels.
  const notPixels: Float32Array = gpu.output.data;
  // @ts-expect-error Unknown priority.
  void denoiser.denoise({ color: byteImage }, { priority: 'fast' });
  // 0.7.0 options and positional progress callbacks stay declared as deprecated.
  void denoiser.denoise({ color: byteImage }, { tiling: 'none', tileOverlap: 16 });
  void denoiser.prepareForImage(64, 64, { tiling: { tileSize: 256 } });
  const positional = (output: { width: number }, _tileData: unknown, tile: { x: number }, index: number, count: number) => {
    void [output.width, tile.x, index, count];
  };
  void denoiser.denoise({ color: byteImage }, { progress: positional });
  void denoiser.denoise({ color: byteImage }, { progress: (event) => void event.region.x });
  void denoiser.denoise({ color: byteImage }).then(({ stats }) => {
    const legacyTiling: 'none' | 'tiles' | 'strips' = stats.tiling;
    const route: 'whole' | 'strips' | 'tiles' = stats.route;
    void [legacyTiling, route];
  });
  void denoiser.prepareForImage(64, 64, { priority: 'throughput' });
  void denoiser.prepareForImage(64, 64, { wholeImage: true, tileOverlap: 16 });
  // @ts-expect-error denoise takes an AbortSignal, not a callback.
  void denoiser.denoise({ color: byteImage }, { signal: () => {} });
  // @ts-expect-error wholeImage is only accepted by the deprecated tileExecute.
  void denoiser.denoise({ color: byteImage }, { wholeImage: true });

  // Deprecated callback API keeps its 0.6 contract.
  denoiser.tileExecute({ color: floatImage, albedo: floatImage, normal: byteImage, done() {} });
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: floatImage, done() {} });
  denoiser.tileExecute({
    color: byteImage, wholeImage: true, tileOverlap: 16, scheduling: 'event-loop',
    progress(output, tileData, tile, index, count) {
      const image: ImageData = output;
      void [image, tileData, tile.x, tile.width, index, count];
    },
    done(image: ImageData) { void image; }
  });
  const last: DenoiseExecutionInfo | undefined = info.lastExecution;
  const legacyStats: UNetExecutionStats | undefined = last;
  const legacyFields = [legacyStats?.tileCount, legacyStats?.tileColumns, legacyStats?.tileOverlap, legacyStats?.tileTimeMs.max];
  void [legacyFields, floatOutput, stats, route, parts, median, imageOutput, gpuOutput, profile, notPixels,
    targetSubmitMs, tileSize, legacyTileSize, legacyKernel];
}

// @ts-expect-error The executor needs a WebGPU device.
new NativeUNetExecutor({}, model);

export { executor, output, precision, matrix, plan, unet, legacy, legacyTwo, legacyUndefined, sameClass, asDenoiser, legacyOptions, legacyEngine, fromLib, deprecatedExecutor, denoiseWithFloatGuides };
