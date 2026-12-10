import Denoiser from './UNet.js';
import type { DenoiserOptions } from './UNet.js';
import { initWebGPUBackend } from './backend.js';
import * as advanced from './advanced.js';
import { warnDeprecated } from './deprecation.js';

export { Denoiser };
export type {
  DeprecatedDenoiseStats,
  PositionalDenoiseOptions,
  Quality,
  Tiling,
  DenoiseExecutionInfo,
  DenoiseImage,
  DenoiseInputs,
  DenoiseOptions,
  DenoiseOutput,
  DenoiseProgress,
  DenoiseProgressCallback,
  DenoiseRegion,
  DenoiseResult,
  DenoiseRoute,
  DenoiseStats,
  DenoiserDebugInfo,
  DenoiserOptions,
  DenoiserRuntimeInfo,
  EngineSetting,
  ExperimentalOptions,
  GPUImageData,
  GPUImageDataOutput,
  HDRImageData,
  KernelInfo,
  Priority,
  Scheduling,
  SubmitTimes,
  TileControllerInfo,
  TileExecuteParams,
  TileProgressCallback,
  UNetEngineSetting,
  UNetExecutionStats,
  UNetOptions
} from './UNet.js';
export type { Tile } from './process.js';
export type { HDRTransfer } from './process.js';
export type { UNetModelSpec } from './modelSpec.js';
export type {
  NativeSubgroupMatrixOptions,
  NativeUNetExecutionProfile,
  NativeUNetGemmOptions,
  NativeUNetKernelSetting,
  NativeUNetLayerTiming,
  NativeUNetPrecisionSetting
} from './nativeUNet.js';
export type {
  OIDNResourceKind,
  OIDNResourceSnapshot,
  OIDNResourceStats
} from './resourceTracker.js';

/** @deprecated Use `Denoiser`. Both names refer to the same class. */
export const UNet = Denoiser;
/** @deprecated Use `Denoiser`. */
export type UNet = Denoiser;

/** TZA weights: a URL to fetch, or the file contents. */
export type DenoiserSource = string | URL | ArrayBuffer | Uint8Array;

async function createDenoiser(tzaBuffer: ArrayBuffer, options: DenoiserOptions = {}) {
  const { device: sharedDevice, ...rest } = options;
  const device = sharedDevice ?? await initWebGPUBackend();
  const tensors = advanced.parseTZA(tzaBuffer);
  const denoiser = new Denoiser(tensors, device, rest);
  await denoiser.prepare();
  return denoiser;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
    return bytes.buffer;
  }
  // Copy only the view's bytes: Buffer#slice in Node shares memory instead of copying.
  return new Uint8Array(bytes).buffer as ArrayBuffer;
}

/**
 * Loads TZA weights, validates them and compiles the shape-independent
 * shaders. A string or URL is fetched; a non-OK HTTP status rejects.
 */
export async function loadDenoiser(source: DenoiserSource, options?: DenoiserOptions): Promise<Denoiser> {
  let buffer: ArrayBuffer;
  if (typeof source === 'string' || source instanceof URL) {
    const response = await fetch(source);
    if (!response.ok) {
      throw new Error(`Failed to load denoiser weights from ${String(source)}: HTTP ${response.status}`);
    }
    buffer = await response.arrayBuffer();
  } else if (source instanceof Uint8Array) {
    buffer = toArrayBuffer(source);
  } else {
    buffer = source;
  }
  return createDenoiser(buffer, options);
}

type InitArgs =
  | [options?: DenoiserOptions]
  | [backend: { device: GPUDevice } | undefined, options: DenoiserOptions | undefined];

/** A third argument selects the `(source, backend, options)` form. */
function resolveInitArgs(args: InitArgs): DenoiserOptions {
  if (args.length >= 2) {
    const device = args[0]?.device;
    return { ...args[1], ...(device ? { device } : {}) };
  }
  return args[0] ?? {};
}

/** @deprecated Use `loadDenoiser(buffer, options)`. */
export function initUNetFromBuffer(tzaBuffer: ArrayBuffer, options?: DenoiserOptions): Promise<Denoiser>;
/** @deprecated Use `loadDenoiser(buffer, { device, ...options })`. */
export function initUNetFromBuffer(
  tzaBuffer: ArrayBuffer,
  backendParams: { device: GPUDevice } | undefined,
  opts: DenoiserOptions | undefined
): Promise<Denoiser>;
export async function initUNetFromBuffer(tzaBuffer: ArrayBuffer, ...args: InitArgs) {
  warnDeprecated('initUNetFromBuffer');
  return createDenoiser(tzaBuffer, resolveInitArgs(args));
}

/** @deprecated Use `loadDenoiser(url, options)`. */
export function initUNetFromURL(modelPath: string, options?: DenoiserOptions): Promise<Denoiser>;
/** @deprecated Use `loadDenoiser(url, { device, ...options })`. */
export function initUNetFromURL(
  modelPath: string,
  backendParams: { device: GPUDevice } | undefined,
  opts: DenoiserOptions | undefined
): Promise<Denoiser>;
export async function initUNetFromURL(modelPath: string, ...args: InitArgs) {
  warnDeprecated('initUNetFromURL');
  // Unlike loadDenoiser, this keeps the 0.6 behavior of not checking the HTTP status.
  const res = await fetch(modelPath);
  return createDenoiser(await res.arrayBuffer(), resolveInitArgs(args));
}

// Low-level APIs moved to `oidn-webgpu/advanced`. These re-exports keep
// existing imports working.

/** @deprecated Import from `oidn-webgpu/advanced`. */
export const parseTZA = advanced.parseTZA;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const planTileGrid = advanced.planTileGrid;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const detectUNetModelSpec = advanced.detectUNetModelSpec;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const validateUNetModel = advanced.validateUNetModel;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const OIDN_UNET_SMALL_SPEC = advanced.OIDN_UNET_SMALL_SPEC;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const OIDN_UNET_LARGE_SPEC = advanced.OIDN_UNET_LARGE_SPEC;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const optimizeModelGraph = advanced.optimizeModelGraph;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const planModelExecution = advanced.planModelExecution;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const NativeUNetExecutor = advanced.NativeUNetExecutor;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type NativeUNetExecutor = advanced.NativeUNetExecutor;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const resolveNativeUNetPrecision = advanced.resolveNativeUNetPrecision;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const selectSubgroupMatrixConfig = advanced.selectSubgroupMatrixConfig;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export const WebNNUNetExecutor = advanced.WebNNUNetExecutor;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type WebNNUNetExecutor = advanced.WebNNUNetExecutor;

/** @deprecated Type of the deprecated `dynamicTile` option, which has no effect; `targetSubmitMs` sets the time target. */
export type DynamicTileOptions = advanced.DynamicTileOptions;
/** @deprecated Type of the deprecated `dynamicTile` option, which has no effect. */
export type DynamicTileSetting = advanced.DynamicTileSetting;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type PlannedTile = advanced.PlannedTile;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type TilePlan = advanced.TilePlan;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type TileRect = advanced.TileRect;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type ModelNodeSpec = advanced.ModelNodeSpec;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type UNetModelGraph = advanced.UNetModelGraph;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type ValidatedUNetModel = advanced.ValidatedUNetModel;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type ExecutableModelNode = advanced.ExecutableModelNode;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type GraphOptimizationOptions = advanced.GraphOptimizationOptions;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type ModelExecutionPlan = advanced.ModelExecutionPlan;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type ModelValueShape = advanced.ModelValueShape;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type OptimizedModelGraph = advanced.OptimizedModelGraph;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type NativeSubgroupMatrixConfig = advanced.NativeSubgroupMatrixConfig;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type NativeUNetGemmWorkgroup = advanced.NativeUNetGemmWorkgroup;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type NativeUNetKernel = advanced.NativeUNetKernel;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type NativeUNetOptions = advanced.NativeUNetOptions;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type NativeUNetPrecision = advanced.NativeUNetPrecision;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type WebNNRuntimeSupport = advanced.WebNNRuntimeSupport;
/** @deprecated Import from `oidn-webgpu/advanced`. */
export type WebNNUNetOptions = advanced.WebNNUNetOptions;
