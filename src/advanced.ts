/**
 * Low-level building blocks for tools, benchmarks and custom pipelines:
 * TZA parsing, model descriptors and validation, graph planning, tile
 * planning, and the network executors used by `Denoiser`. Import from
 * `oidn-webgpu/advanced`. These APIs follow semver, but they change more
 * often than the main entry point.
 */
export { parseTZA } from './tza.js';
export type { HostTensor } from './tza.js';
export { planTileGrid } from './tileScheduler.js';
export type {
  DynamicTileOptions,
  DynamicTileSetting,
  PlannedTile,
  TilePlan,
  TileRect
} from './tileScheduler.js';
export {
  detectUNetModelSpec,
  OIDN_UNET_LARGE_SPEC,
  OIDN_UNET_SMALL_SPEC,
  validateUNetModel
} from './modelSpec.js';
export type {
  ModelNodeSpec,
  UNetModelGraph,
  UNetModelSpec,
  ValidatedUNetModel
} from './modelSpec.js';
export { optimizeModelGraph, planModelExecution } from './graphOptimizer.js';
export type {
  ExecutableModelNode,
  GraphOptimizationOptions,
  ModelExecutionPlan,
  ModelValueShape,
  OptimizedModelGraph
} from './graphOptimizer.js';
export {
  NativeUNetExecutor,
  resolveNativeUNetPrecision,
  selectSubgroupMatrixConfig
} from './nativeUNet.js';
export type {
  NativeSubgroupMatrixConfig,
  NativeSubgroupMatrixOptions,
  NativeUNetGemmWorkgroup,
  NativeUNetGemmOptions,
  NativeUNetExecutionProfile,
  NativeUNetKernel,
  NativeUNetKernelSetting,
  NativeUNetLayerTiming,
  NativeUNetOptions,
  NativeUNetPrecision,
  NativeUNetPrecisionSetting
} from './nativeUNet.js';
export { WebNNUNetExecutor } from './webnnUNet.js';
export type { WebNNRuntimeSupport, WebNNUNetOptions } from './webnnUNet.js';
