/**
 * Low-level building blocks for tools, benchmarks and custom pipelines:
 * TZA parsing, model descriptors and validation, graph planning, tile
 * planning, and the network executors used by `Denoiser`. Import from
 * `oidn-webgpu/advanced`. These APIs follow semver, but they change more
 * often than the main entry point.
 */
export { parseTZA } from './tza';
export type { HostTensor } from './tza';
export { planTileGrid } from './tileScheduler';
export type {
  DynamicTileOptions,
  DynamicTileSetting,
  PlannedTile,
  TilePlan,
  TileRect
} from './tileScheduler';
export {
  detectUNetModelSpec,
  OIDN_UNET_LARGE_SPEC,
  OIDN_UNET_SMALL_SPEC,
  validateUNetModel
} from './modelSpec';
export type {
  ModelNodeSpec,
  UNetModelGraph,
  UNetModelSpec,
  ValidatedUNetModel
} from './modelSpec';
export { optimizeModelGraph, planModelExecution } from './graphOptimizer';
export type {
  ExecutableModelNode,
  GraphOptimizationOptions,
  ModelExecutionPlan,
  ModelValueShape,
  OptimizedModelGraph
} from './graphOptimizer';
export {
  NativeUNetExecutor,
  resolveNativeUNetPrecision,
  selectSubgroupMatrixConfig
} from './nativeUNet';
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
} from './nativeUNet';
export { WebNNUNetExecutor } from './webnnUNet';
export type { WebNNRuntimeSupport, WebNNUNetOptions } from './webnnUNet';
