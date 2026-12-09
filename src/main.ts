import UNet from './UNet';
import type { UNetOptions } from './UNet';
import { initWebGPUBackend } from './backend';
import * as advanced from './advanced';

export { UNet };
export type {
  GPUImageData,
  GPUImageDataOutput,
  HDRImageData,
  UNetDenoiseOptions,
  UNetDenoiseResult,
  UNetEngineSetting,
  UNetExecutionStats,
  UNetExperimentalOptions,
  UNetImage,
  UNetInputs,
  UNetOptions,
  UNetOutput,
  UNetProgressCallback,
  UNetScheduling,
  UNetTiling
} from './UNet';
export type { Tile } from './process';
export type { Quality } from './quality.js';
export type { HDRTransfer } from './process';
export type { DynamicTileSetting } from './tileScheduler';
export type { UNetModelSpec } from './modelSpec';
export type {
  NativeSubgroupMatrixOptions,
  NativeUNetExecutionProfile,
  NativeUNetGemmOptions,
  NativeUNetKernelSetting,
  NativeUNetLayerTiming,
  NativeUNetPrecisionSetting
} from './nativeUNet';
export type {
  OIDNResourceKind,
  OIDNResourceSnapshot,
  OIDNResourceStats
} from './resourceTracker';

/** Options for `initUNetFromURL` and `initUNetFromBuffer`. */
export interface UNetInitOptions extends UNetOptions {
  /**
   * Device to run on. Without one, the library requests a high-performance
   * adapter with every optional feature it can use.
   */
  device?: GPUDevice;
}

/** @deprecated Pass `device` in the init options instead. */
export interface UNetBackendParams {
  device: GPUDevice;
}

type InitArgs =
  | [options?: UNetInitOptions]
  | [backend: UNetBackendParams | undefined, options: UNetOptions | undefined];

/** A third argument selects the deprecated `(source, backend, options)` form. */
function resolveInitArgs(args: InitArgs): { device?: GPUDevice; options: UNetOptions } {
  if (args.length >= 2) {
    return { device: args[0]?.device, options: args[1] ?? {} };
  }
  const { device, ...options } = args[0] ?? {};
  return { device, options };
}

async function createUNet(tzaBuffer: ArrayBuffer, args: InitArgs) {
  const { device: sharedDevice, options } = resolveInitArgs(args);
  const device = sharedDevice ?? await initWebGPUBackend();
  const tensors = advanced.parseTZA(tzaBuffer);
  const unet = new UNet(tensors, device, options);
  await unet.prepare();
  return unet;
}

/** Loads TZA weights from memory, validates them and compiles the shaders. */
export function initUNetFromBuffer(tzaBuffer: ArrayBuffer, options?: UNetInitOptions): Promise<UNet>;
/** @deprecated Use `initUNetFromBuffer(buffer, { device, ...options })`. */
export function initUNetFromBuffer(
  tzaBuffer: ArrayBuffer,
  backendParams: UNetBackendParams | undefined,
  opts: UNetOptions | undefined
): Promise<UNet>;
export async function initUNetFromBuffer(tzaBuffer: ArrayBuffer, ...args: InitArgs) {
  return createUNet(tzaBuffer, args);
}

/** Fetches TZA weights, validates them and compiles the shaders. */
export function initUNetFromURL(modelPath: string, options?: UNetInitOptions): Promise<UNet>;
/** @deprecated Use `initUNetFromURL(url, { device, ...options })`. */
export function initUNetFromURL(
  modelPath: string,
  backendParams: UNetBackendParams | undefined,
  opts: UNetOptions | undefined
): Promise<UNet>;
export async function initUNetFromURL(modelPath: string, ...args: InitArgs) {
  const res = await fetch(modelPath);
  return createUNet(await res.arrayBuffer(), args);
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

/** @deprecated Use `targetSubmitMs`, `maxTileSize` or `dynamicTile: false`. */
export type DynamicTileOptions = advanced.DynamicTileOptions;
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
