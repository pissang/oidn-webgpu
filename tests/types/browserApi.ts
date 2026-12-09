/// <reference types="@webgpu/types" />
// Compiled by types.test.mjs against the built declarations in lib/.
import {
  initUNetFromURL,
  NativeUNetExecutor,
  resolveNativeUNetPrecision,
  selectSubgroupMatrixConfig,
  type NativeSubgroupMatrixConfig,
  type NativeUNetKernel,
  type NativeUNetPrecision,
  type Quality,
  type UNetTiling,
  type ValidatedUNetModel
} from '../../lib/main.js';

declare const device: GPUDevice;
declare const model: ValidatedUNetModel;
declare const color: GPUBuffer;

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
const unet = initUNetFromURL('weights.tza', { device }, { quality: 'fast' });

async function denoiseWithFloatGuides() {
  const denoiser = await unet;
  const quality: Quality = denoiser.getRuntimeInfo().quality;
  const floatImage = { data: new Float32Array(64 * 64 * 4), width: 64, height: 64 };
  const byteImage = new ImageData(64, 64);
  denoiser.tileExecute({ color: floatImage, albedo: floatImage, normal: byteImage, done() {} });
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: floatImage, done() {} });
  const tiling: UNetTiling = 'none';
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: byteImage, tiling, done() {} });
  void denoiser.prepareForImage(64, 64, { tiling: 'tiles' });
  const ran: 'none' | 'tiles' | 'strips' | undefined = denoiser.getRuntimeInfo().lastExecution?.tiling;
  // @ts-expect-error Unknown tiling mode.
  denoiser.tileExecute({ color: byteImage, albedo: byteImage, normal: byteImage, tiling: 'whole', done() {} });
  void ran;
  return quality;
}

// @ts-expect-error The executor needs a WebGPU device.
new NativeUNetExecutor({}, model);

export { executor, output, precision, matrix, unet };
