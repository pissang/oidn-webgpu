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
  type DenoiseResult,
  type DenoiseStats,
  type DenoiserOptions,
  type EngineSetting,
  type NativeUNetExecutionProfile,
  type Quality,
  type Tiling,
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
  tiling: 'auto',
  targetSubmitMs: 16,
  experimental: { engine: 'wgsl', kernel: 'auto' }
};
const unet: Promise<Denoiser> = loadDenoiser('weights.tza', options);
void loadDenoiser(new URL('https://example.test/weights.tza'));
void loadDenoiser(tza, { device });
void loadDenoiser(new Uint8Array(tza));
const legacy: Promise<UNet> = initUNetFromURL('weights.tza', { device }, { quality: 'fast' });
const legacyTwo: Promise<Denoiser> = initUNetFromURL('weights.tza', { device, hdr: true });
const legacyUndefined = initUNetFromBuffer(tza, undefined, { hdr: true });
const fromLib = initFromLib('weights.tza', { device });
// Deprecated aliases name the same class and option types.
const sameClass: typeof Denoiser = UNet;
const asDenoiser: Denoiser = null as unknown as UNet;
const legacyOptions: UNetOptions = options;
const engineSetting: EngineSetting = 'wgsl';
const legacyEngine: UNetEngineSetting = engineSetting;
// @ts-expect-error Unknown tiling mode.
void loadDenoiser(tza, { device, tiling: 'whole' });
void loadDenoiser(tza, { device, tiling: { tileSize: 256 } });
// @ts-expect-error tileSize is a number of pixels.
void loadDenoiser(tza, { device, tiling: { tileSize: 'x' } });
// Deprecated tiling options still type-check.
void loadDenoiser(tza, { device, maxTileSize: 256, dynamicTile: false });
// @ts-expect-error Unknown experimental engine.
void loadDenoiser(tza, { experimental: { engine: 'cpu' } });
// @ts-expect-error Weights are a URL, a string or bytes.
void loadDenoiser(new Blob());
// @ts-expect-error The old form's backend argument needs a device.
initUNetFromBuffer(tza, {}, {});

async function denoiseWithFloatGuides() {
  const denoiser = await unet;
  const quality: Quality = denoiser.getRuntimeInfo().quality;
  const defaultTiling: Tiling = denoiser.getRuntimeInfo().tiling;
  const targetSubmitMs: number = denoiser.getRuntimeInfo().targetSubmitMs;
  const floatImage = { data: new Float32Array(64 * 64 * 4), width: 64, height: 64 };
  const byteImage = new ImageData(64, 64);

  const cpu = await denoiser.denoise({ color: floatImage, albedo: floatImage, normal: byteImage });
  const floatOutput: Float32Array = cpu.output.data;
  const stats: DenoiseStats = cpu.stats;
  const legacyStats: UNetExecutionStats = stats;
  const ldr = await denoiser.denoise({ color: byteImage }, {
    signal: new AbortController().signal,
    tiling: 'none',
    scheduling: 'animation-frame',
    progress(outputImage, tileData, tile, index, count) {
      const image: ImageData = outputImage;
      void [image, tileData, tile.x, index, count];
    }
  });
  const imageOutput: ImageData = ldr.output;
  const gpu: DenoiseResult<{ data: GPUBuffer; width: number; height: number }> =
    await denoiser.denoise({ color: { data: color, width: 64, height: 64 } }, { profile: true, denoiseAlpha: true });
  const gpuOutput: GPUBuffer = gpu.output.data;
  const profile: NativeUNetExecutionProfile | undefined = gpu.profile;
  // @ts-expect-error GPU output is a buffer, not CPU pixels.
  const notPixels: Float32Array = gpu.output.data;
  // @ts-expect-error Unknown tiling mode.
  void denoiser.denoise({ color: byteImage }, { tiling: 'whole' });
  await denoiser.denoise({ color: byteImage }, { tiling: { tileSize: 384 } });
  void denoiser.prepareForImage(64, 64, { tiling: { tileSize: 384 } });
  // @ts-expect-error tileSize is required in the object form.
  void denoiser.denoise({ color: byteImage }, { tiling: {} });
  // @ts-expect-error tileSize is a number of pixels.
  void denoiser.denoise({ color: byteImage }, { tiling: { tileSize: 'x' } });
  const fixedDefault: Tiling = { tileSize: 512 };
  void fixedDefault;
  // @ts-expect-error denoise takes an AbortSignal, not a callback.
  void denoiser.denoise({ color: byteImage }, { signal: () => {} });
  // @ts-expect-error wholeImage is only accepted by the deprecated tileExecute.
  void denoiser.denoise({ color: byteImage }, { wholeImage: true });

  // Deprecated callback API.
  denoiser.tileExecute({ color: floatImage, albedo: floatImage, normal: byteImage, done() {} });
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: floatImage, done() {} });
  const tiling: Tiling = 'none';
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: byteImage, tiling, done() {} });
  denoiser.tileExecute({ color: byteImage, wholeImage: true, done(image: ImageData) { void image; } });
  void denoiser.prepareForImage(64, 64, { tiling: 'tiles' });
  const ran: 'none' | 'tiles' | 'strips' | undefined = denoiser.getRuntimeInfo().lastExecution?.tiling;
  // @ts-expect-error Unknown tiling mode.
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: byteImage, tiling: 'whole', done() {} });
  void [ran, legacyStats, floatOutput, stats, imageOutput, gpuOutput, profile, notPixels, defaultTiling, targetSubmitMs];
  return quality;
}

// @ts-expect-error The executor needs a WebGPU device.
new NativeUNetExecutor({}, model);

export { executor, output, precision, matrix, plan, unet, legacy, legacyTwo, legacyUndefined, sameClass, asDenoiser, legacyOptions, legacyEngine, fromLib, deprecatedExecutor, denoiseWithFloatGuides };
