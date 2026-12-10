import { HostTensor } from './tza.js';
import { Tile, type HDRTransfer } from './process.js';
import type { DynamicTileSetting } from './tileScheduler.js';
import { OIDN_TILE_ALIGNMENT, planTileGrid } from './tileScheduler.js';
import { tileInputShapes } from './defaultGPUTilePlanner.js';
import {
  detectUNetModelSpec,
  OIDN_UNET_LARGE_SPEC,
  OIDN_UNET_SMALL_SPEC,
  validateUNetModel,
  type UNetModelSpec,
  type ValidatedUNetModel
} from './modelSpec.js';
import {
  NativeUNetExecutor,
  type NativeSubgroupMatrixOptions,
  type NativeUNetGemmOptions,
  type NativeUNetKernelSetting,
  type NativeUNetExecutionProfile,
  type NativeUNetPrecisionSetting
} from './nativeUNet.js';
import { WebNNUNetExecutor } from './webnnUNet.js';
import {
  normalizeDenoiserOptions,
  normalizePriority,
  normalizeRunOptions,
  type DenoiserConfig,
  type PriorityOptions
} from './denoiserConfig.js';
import { warnDeprecated } from './deprecation.js';
import { DenoiseRun, type RunComplete, type RunParams } from './denoiseRun.js';
import { DenoiseSession, DeviceLossMonitor, type DenoiserBackend } from './denoiseSession.js';

export type EngineSetting = 'auto' | 'wgsl' | 'webnn';
/** @deprecated Use `EngineSetting`. */
export type UNetEngineSetting = EngineSetting;

/**
 * Settings for benchmarking and hardware experiments. They may change or be
 * removed in any release and are not covered by semver.
 * @experimental
 */
export interface ExperimentalOptions {
  /** `auto` and `wgsl` use the WGSL runtime; `webnn` uses WebNN. Defaults to `auto`. */
  engine?: EngineSetting;
  /** Convolution kernel. `auto` (default) selects per layer. */
  kernel?: NativeUNetKernelSetting;
  /** Implicit-GEMM tuning for the WGSL runtime. */
  gemm?: NativeUNetGemmOptions;
  /**
   * `kernel: 'subgroup-matrix'` tuning. The kernel needs a GPUDevice created
   * with `subgroups` and `chromium-experimental-subgroup-matrix`.
   */
  subgroupMatrix?: NativeSubgroupMatrixOptions;
}

/** @deprecated Use `DenoiserOptions`. */
export type UNetOptions = DenoiserOptions;

export interface DenoiserOptions {
  /**
   * Device to run on. Without one, `loadDenoiser` requests a high-performance
   * adapter with every optional feature the library can use.
   */
  device?: GPUDevice;
  /** Color is linear HDR. Must match the weights. Defaults to `false`. */
  hdr?: boolean;
  /** HDR transfer function expected by the trained model. Defaults to PU. */
  hdrTransfer?: HDRTransfer;
  /** `auto` selects FP16 when shader-f16 was enabled on the GPUDevice. */
  precision?: NativeUNetPrecisionSetting;
  /**
   * GPU time to aim for per submission of a `'responsive'` call, in
   * milliseconds. Defaults to 16.
   */
  targetSubmitMs?: number;
  /** Versioned topology descriptor for future/custom OIDN TZA models. */
  modelSpec?: UNetModelSpec;
  /** @experimental Not covered by semver. Takes precedence over the deprecated top-level fields. */
  experimental?: ExperimentalOptions;
  /**
   * The model reads albedo and normal images. A value that does not match
   * the weights throws.
   * @deprecated Inferred from the weights: 9 input channels read guides, 3 do not. Remove it.
   */
  aux?: boolean;
  /** @deprecated No effect. Remove it. */
  maxTileSize?: number;
  /** @deprecated No effect, except that `'none'` makes `'throughput'` the default priority. Remove it. */
  tiling?: Tiling;
  /** @deprecated No effect. Remove it. */
  quality?: Quality;
  /** @deprecated No effect. Remove it; `targetSubmitMs` sets the GPU time per submission. */
  dynamicTile?: DynamicTileSetting;
  /** @deprecated Use `experimental.engine`. */
  engine?: EngineSetting;
  /** @deprecated Use `experimental.kernel`. */
  kernel?: NativeUNetKernelSetting;
  /** @deprecated Use `experimental.gemm`. */
  gemm?: NativeUNetGemmOptions;
  /** @deprecated Use `experimental.subgroupMatrix`. */
  subgroupMatrix?: NativeSubgroupMatrixOptions;
}

/** Linear HDR color, or a floating-point albedo or normal image, as RGBA. */
export interface HDRImageData {
  data: Float32Array;
  width: number;
  height: number;
}

/** GPU input: tightly packed RGBA f32 buffer, or a float texture. */
export interface GPUImageData {
  data: GPUBuffer | GPUTexture;
  width: number;
  height: number;
}

/** GPU output: a library-owned RGBA f32 buffer, reused by the next run. */
export interface GPUImageDataOutput {
  data: GPUBuffer;
  width: number;
  height: number;
}

export type DenoiseImage = ImageData | HDRImageData | GPUImageData;

/** Output type for a color input of type `T`. */
export type DenoiseOutput<T extends DenoiseImage> = T extends GPUImageData ? GPUImageDataOutput : T;

export interface DenoiseInputs<T extends DenoiseImage = DenoiseImage> {
  color: T;
  /** Required exactly when the model reads auxiliary images. */
  albedo?: DenoiseImage;
  /** Required exactly when the model reads auxiliary images. */
  normal?: DenoiseImage;
}

/** A rectangle of the image, in pixels. */
export interface DenoiseRegion {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** One finished part of a `denoise` call. */
export interface DenoiseProgress<T extends DenoiseImage = DenoiseImage> {
  /** The whole output; regions not reported yet hold the input. */
  output: DenoiseOutput<T>;
  /** Output rectangle this part wrote. */
  region: DenoiseRegion;
  /** CPU input: the pixels of `region`. GPU input: `undefined`. */
  data: T extends GPUImageData ? undefined : T;
  /** Zero-based index of this part. */
  index: number;
  /** Number of parts of the call. */
  count: number;
}

export type DenoiseProgressCallback<T extends DenoiseImage> = (
  progress: DenoiseProgress<T>
) => void | Promise<void>;

export type Scheduling = 'animation-frame' | 'event-loop';

/**
 * How a `denoise` call shares the GPU.
 * - `'responsive'` splits the image into one tile, row strips or rectangular
 *   tiles so each submission takes about `targetSubmitMs`, and yields between
 *   submissions.
 * - `'throughput'` submits the whole image at once when it fits the device
 *   limits, which can occupy the GPU for the whole call, and otherwise
 *   behaves like `'responsive'`.
 */
export type Priority = 'responsive' | 'throughput';

/** @deprecated 0.7.0 partitioning option; `'none'` maps to `priority: 'throughput'`, other values have no effect. */
export type Tiling = 'auto' | 'none' | 'tiles' | { tileSize: number };

/** @deprecated 0.7.0 option with no effect. */
export type Quality = 'high' | 'balanced' | 'fast';

export interface DenoiseOptions<T extends DenoiseImage = DenoiseImage> {
  /** Aborting rejects the promise with a DOMException named `AbortError`. */
  signal?: AbortSignal;
  /**
   * Called after each part is submitted on the GPU or written on the CPU. A
   * callback that declares two or more parameters receives the deprecated
   * 0.7.0 positional arguments instead (`TileProgressCallback`).
   */
  progress?: DenoiseProgressCallback<T>;
  /** Defaults to `'responsive'`. */
  priority?: Priority;
  /** How JavaScript yields between GPU submissions. Defaults to `'event-loop'`. */
  scheduling?: Scheduling;
  /**
   * HDR only: multiplies color before the transfer function and divides the
   * output by it. Must be positive and finite. Defaults to the average
   * log luminance scale for CPU input and 1 for GPU input. Ignored for LDR.
   */
  inputScale?: number;
  /** GPU input only: denoise the alpha channel and pass RGB through. */
  denoiseAlpha?: boolean;
  /** Return per-layer GPU timings. Needs `timestamp-query` and the WGSL engine. */
  profile?: boolean;
  /** @deprecated Use `priority`: `'none'` is `'throughput'`; other values have no effect. */
  tiling?: Tiling;
  /** @deprecated No effect. */
  tileOverlap?: number;
}

/** @deprecated `DenoiseOptions` with a 0.7.0 positional `progress` callback. */
export interface PositionalDenoiseOptions<T extends DenoiseImage = DenoiseImage>
  extends Omit<DenoiseOptions<T>, 'progress'> {
  progress?: TileProgressCallback<T>;
}

export interface DenoiseResult<T extends DenoiseImage = DenoiseImage> {
  output: DenoiseOutput<T>;
  stats: DenoiseStats & DeprecatedDenoiseStats;
  /** Present when `profile: true` was passed and the device can profile. */
  profile?: NativeUNetExecutionProfile;
}

function abortError() {
  return new DOMException('The denoise operation was aborted.', 'AbortError');
}

/** The route a call ran: one tile, row strips, or rectangular tiles. */
export type DenoiseRoute = 'whole' | 'strips' | 'tiles';

/**
 * Time per submission in milliseconds, from encoding to queue completion. It
 * includes CPU encoding and waits behind earlier queued work, so it can exceed
 * GPU execution time; `profile: true` reports GPU time.
 */
export interface SubmitTimes {
  min: number;
  median: number;
  mean: number;
  max: number;
}

export interface DenoiseStats {
  route: DenoiseRoute;
  /** Number of tiles or strips; 1 for `'whole'`. */
  parts: number;
  /** Wall time from the call to completion, in milliseconds. */
  durationMs: number;
  submitMs: SubmitTimes;
}

/** 0.7.0 fields of `DenoiseResult.stats`; readable, but not enumerable. */
export interface DeprecatedDenoiseStats {
  /** @deprecated Use `route`; `'none'` is `'whole'`. */
  tiling: 'none' | 'tiles' | 'strips';
  /** @deprecated Use `parts`. */
  tileCount: number;
  /** @deprecated Use `submitMs`. */
  tileTimeMs: SubmitTimes;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  width: number;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  height: number;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  tileColumns: number;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  tileRows: number;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  tileOverlap: number;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  inputPixelCount: number;
  /** @deprecated Read `getRuntimeInfo().lastExecution`. */
  inputShapeCount: number;
}

/** `DenoiseStats` of the latest completed call with its grid, from `getRuntimeInfo()`. */
export interface DenoiseExecutionInfo extends DenoiseStats {
  width: number;
  height: number;
  /** Columns of the grid; for strips, the column windows, usually 1. */
  tileColumns: number;
  /** Rows of the grid; for strips, the strips per column. */
  tileRows: number;
  /** Per-side context at a seam in pixels; 0 for one tile and single-column strips. */
  tileOverlap: number;
  /** Network input pixels of all parts, including overlap and padding. */
  inputPixelCount: number;
  /** Distinct network input shapes. */
  inputShapeCount: number;
  /** @deprecated Use `parts`. */
  tileCount: number;
  /** @deprecated Use `submitMs`. */
  tileTimeMs: SubmitTimes;
}

/** @deprecated Use `DenoiseExecutionInfo`, or `DenoiseStats` for the result of `denoise`. */
export type UNetExecutionStats = DenoiseExecutionInfo;

/** State of the rectangular tile size controller. */
export interface TileControllerInfo {
  /** Adapts the tile edge toward `targetSubmitMs`. */
  enabled: boolean;
  currentTileSize: number;
  minTileSize: number;
  maxTileSize: number;
  targetTileTimeMs: number;
}

/** Kernel configuration of the WGSL engine. */
export interface KernelInfo {
  configured: NativeUNetKernelSetting;
  gemm: NativeUNetExecutor['gemm'];
  maxSpatialInputBlocks: number;
  subgroupsAvailable: boolean;
  subgroupMatrix: NativeUNetExecutor['subgroupMatrix'];
}

/** Diagnostics of `getRuntimeInfo()`; the fields may change in any release. */
export interface DenoiserDebugInfo {
  /** WGSL engine only. */
  kernel?: KernelInfo;
  /** WebNN engine only. */
  webnn?: WebNNUNetExecutor['support'];
  tileController: TileControllerInfo;
}

export interface DenoiserRuntimeInfo {
  configuredEngine: EngineSetting;
  gpuEngine: 'webnn' | 'wgsl';
  precision: NativeUNetExecutor['precision'];
  aux: boolean;
  hdr: boolean;
  hdrTransfer: HDRTransfer;
  model: string;
  modelFamily: UNetModelSpec['family'];
  inputChannels: number;
  /** GPU time to aim for per submission, in milliseconds. */
  targetSubmitMs: number;
  resources: ReturnType<NativeUNetExecutor['getResourceInfo']>;
  /** The latest completed call. */
  lastExecution?: DenoiseExecutionInfo;
  /** Calls that have started and not settled. */
  activeExecutionCount: number;
  debug: DenoiserDebugInfo;
  /** @deprecated Read `debug.kernel`. */
  kernel?: KernelInfo;
  /** @deprecated Read `debug.webnn`. */
  webnn?: WebNNUNetExecutor['support'];
  /** @deprecated Read `debug.tileController`. */
  dynamicTile: TileControllerInfo;
}

/** Positional progress callback of the deprecated `tileExecute` and of 0.7.0 `denoise`. */
export type TileProgressCallback<T extends DenoiseImage> = (
  outputData: DenoiseOutput<T>,
  tileData: DenoiseOutput<T> | undefined,
  tile: Tile,
  currentIdx: number,
  totalIdx: number
) => void | Promise<void>;

/** Parameters of the deprecated `tileExecute`. */
export interface TileExecuteParams<T extends DenoiseImage> extends DenoiseInputs<T> {
  denoiseAlpha?: boolean;
  scheduling?: Scheduling;
  /** @deprecated `true` is `priority: 'throughput'`; `false` is the default `'responsive'`. */
  wholeImage?: boolean;
  /** @deprecated No effect; tiles use the default overlap. */
  tileOverlap?: number;
  progress?: TileProgressCallback<T>;
  done: (outputData: DenoiseOutput<T>) => void | Promise<void>;
  /** Receives asynchronous execution, queue, and callback failures. */
  error?: (reason: unknown) => void | Promise<void>;
}

/** Creates the executors of a denoiser. */
export type DenoiserBackendFactory = (
  device: GPUDevice,
  model: ValidatedUNetModel,
  config: DenoiserConfig
) => DenoiserBackend;

/** @internal Construction hooks for the library's tests and GPU checks; not covered by semver. */
export interface DenoiserInternals {
  /** Replaces the executors. */
  backend?: DenoiserBackendFactory;
  /**
   * Forces rectangular tiles of this output edge in pixels, aligned down to
   * 16, on `'responsive'` calls, without row strips or tile growth.
   */
  tileSize?: number;
}

function createBackend(device: GPUDevice, model: ValidatedUNetModel, config: DenoiserConfig): DenoiserBackend {
  if (config.engine === 'webnn') {
    return { webnn: new WebNNUNetExecutor(device, model, { precision: config.precision }) };
  }
  return {
    native: new NativeUNetExecutor(device, model, {
      precision: config.precision,
      kernel: config.kernel,
      gemm: config.gemm,
      subgroupMatrix: config.subgroupMatrix
    })
  };
}

function controllerInfo(session: DenoiseSession): TileControllerInfo {
  const { enabled, tileSize, minTileSize, maxTileSize, targetTileTimeMs } = session.tiling.controller;
  return { enabled, currentTileSize: tileSize, minTileSize, maxTileSize, targetTileTimeMs };
}

function kernelInfo(native: NativeUNetExecutor): KernelInfo {
  return {
    configured: native.kernelSetting,
    gemm: native.gemm,
    maxSpatialInputBlocks: native.maxSpatialInputBlocks,
    subgroupsAvailable: native.subgroupsAvailable,
    subgroupMatrix: native.subgroupMatrix
  };
}

/** Adapts a positional callback to the progress event. */
function positionalProgress<T extends DenoiseImage>(progress: TileProgressCallback<T>): DenoiseProgressCallback<T> {
  return ({ output, data, region, index, count }) =>
    progress(output, data as DenoiseOutput<T> | undefined, new Tile(region.x, region.y, region.width, region.height), index, count);
}

/**
 * A callback that declares two or more parameters follows the 0.7.0
 * positional contract; one with fewer receives the progress event.
 */
function normalizeProgress<T extends DenoiseImage>(
  progress: DenoiseProgressCallback<T> | TileProgressCallback<T> | undefined
): DenoiseProgressCallback<T> | undefined {
  if (!progress || progress.length < 2) return progress as DenoiseProgressCallback<T> | undefined;
  warnDeprecated('positionalProgress');
  return positionalProgress(progress as TileProgressCallback<T>);
}

class Denoiser {
  private _device: GPUDevice;
  private _engine: EngineSetting;
  private _session: DenoiseSession;

  /**
   * Prefer `loadDenoiser`, which also parses the weights and compiles the
   * shaders. Call `prepare()` before the first denoise.
   * @param internals Internal; not covered by semver.
   */
  constructor(
    hostTensors: Map<string, HostTensor>,
    device: GPUDevice,
    opts: DenoiserOptions = {},
    internals: DenoiserInternals = {}
  ) {
    const config = normalizeDenoiserOptions(opts);
    this._engine = config.engine;
    const modelSpec = config.modelSpec ?? detectUNetModelSpec(hostTensors);
    const validatedModel = validateUNetModel(hostTensors, modelSpec);

    // Infer aux from the weights unless it was given explicitly.
    const aux = config.aux ?? validatedModel.inputChannels === 9;
    const expectedInputChannels = aux ? 9 : 3;
    if (validatedModel.inputChannels !== expectedInputChannels) {
      throw new Error(
        `OIDN model expects ${validatedModel.inputChannels} input channels, ` +
          `but aux=${aux} provides ${expectedInputChannels}`
      );
    }

    this._device = device;
    const deviceLoss = new DeviceLossMonitor(device);
    const backend = (internals.backend ?? createBackend)(device, validatedModel, config);
    const native = backend.native;
    const automaticKernels = native
      ? (modelSpec === OIDN_UNET_SMALL_SPEC || modelSpec === OIDN_UNET_LARGE_SPEC) &&
        native.precision === 'fp16' && native.kernelSetting === 'auto' &&
        config.gemm === undefined && config.subgroupMatrix === undefined
      : undefined;
    this._session = new DenoiseSession(
      device, validatedModel.spec, validatedModel.inputChannels, aux, config, backend, automaticKernels, deviceLoss,
      internals.tileSize
    );
  }

  getDevice() {
    return this._device;
  }

  /** Completes backend compilation before first interactive use. */
  async prepare() {
    const session = this._session;
    if (session.webnn) {
      await session.webnn.prepare();
      const overlap = session.defaultTileOverlap;
      const { tileSize, minTileSize } = session.tiling.controller;
      await session.webnn.prewarm(
        [...new Set([tileSize, minTileSize])].map((edge) => ({
          width: edge + 2 * overlap,
          height: edge + 2 * overlap
        }))
      );
      return;
    }
    await session.native!.prepare();
  }

  /**
   * Prepares the input shapes selected for an image before its first denoise.
   * Hosts can call this while they still display their model-loading state.
   * Pass the `priority` of the `denoise` calls that follow.
   */
  async prepareForImage(
    width: number,
    height: number,
    options: {
      /** Defaults to `'responsive'`. */
      priority?: Priority;
      /** @deprecated Use `priority`: `true` is `'throughput'`, `false` is `'responsive'`. */
      wholeImage?: boolean;
      /** @deprecated No effect. */
      tileOverlap?: number;
      /** @deprecated Use `priority`: `'none'` is `'throughput'`; other values have no effect. */
      tiling?: Tiling;
    } = {}
  ) {
    const session = this._session;
    const priority = normalizePriority(options as PriorityOptions, session.defaultPriority);
    const route = session.resolveRoute(width, height, priority);
    const plan = planTileGrid(
      width,
      height,
      route.whole
        ? Math.ceil(Math.max(width, height) / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT
        : route.controller.tileSize,
      session.defaultTileOverlap
    );
    const shapes = tileInputShapes(plan);
    const pending = session.automaticTilePreparation;
    if (pending) await pending.catch(() => undefined);
    const size = `${width}x${height}`;
    const executor = session.native;
    const layeredRoute = session.layeredRoutes.get(size);
    if (!route.whole && executor && route.automatic && layeredRoute !== 'tiles' &&
        session.layeredKernels(executor) && plan.tiles.length > 1) {
      // Matches the automatic route that GPUBuffer inputs take on their first frame.
      if (executor.currentLayered(width, height)) return;
      // Staging keeps the resident workspace and outputs, including those of a
      // strip run in progress; the next denoise of this size takes over. When
      // both do not fit the budget, staging compiles now and allocates later.
      const staged = await session.stageLayered(executor, width, height, session.hdr);
      session.layeredRoutes.set(size, staged ? 'strips' : 'tiles');
      if (staged) return;
    }
    // A strip workspace stays resident until a tiled run of another size retires it.
    await session.webnn?.prewarm(shapes);
    session.native?.prewarm(shapes);
  }

  /**
   * The resolved configuration, the latest completed call and GPU resources.
   * `debug` holds diagnostics that may change in any release.
   */
  getRuntimeInfo(): DenoiserRuntimeInfo {
    const session = this._session;
    const native = session.native;
    const executor = session.webnn ?? native!;
    const debug: DenoiserDebugInfo = {
      kernel: native ? kernelInfo(native) : undefined,
      webnn: session.webnn?.support,
      tileController: controllerInfo(session)
    };
    return {
      configuredEngine: this._engine,
      gpuEngine: session.webnn ? 'webnn' : 'wgsl',
      precision: executor.precision,
      aux: session.aux,
      hdr: session.hdr,
      hdrTransfer: session.hdrTransfer,
      model: session.modelSpec.id,
      modelFamily: session.modelSpec.family,
      inputChannels: session.inputChannels,
      targetSubmitMs: session.tiling.controller.targetTileTimeMs,
      resources: executor.getResourceInfo(),
      lastExecution: session.lastExecution,
      activeExecutionCount: session.deviceLoss.activeCount,
      debug,
      kernel: debug.kernel,
      webnn: debug.webnn,
      dynamicTile: debug.tileController
    };
  }

  /**
   * Captures network GPU timestamps across every tile of the next image.
   * @deprecated Pass `profile: true` to `denoise`; the profile is in its result.
   */
  profileNextExecution() {
    warnDeprecated('profileNextExecution');
    if (!this._session.canProfile()) return false;
    this._session.profileNextImage = true;
    return true;
  }

  /** @deprecated Pass `profile: true` to `denoise`; the profile is in its result. */
  getLastExecutionProfile() {
    warnDeprecated('getLastExecutionProfile');
    const profile = this._session.lastImageProfile;
    return profile ? Promise.resolve(profile) : undefined;
  }

  /**
   * Denoises one image. Resolves with the output, the execution statistics
   * and, with `profile: true`, per-layer GPU timings. Input validation errors,
   * GPU errors, device loss and exceptions thrown by `progress` reject the
   * promise. Aborting `signal` rejects with a DOMException named `AbortError`;
   * an already-aborted signal rejects without submitting work.
   */
  denoise<T extends DenoiseImage>(inputs: DenoiseInputs<T>, options?: DenoiseOptions<T>): Promise<DenoiseResult<T>>;
  /** @deprecated Declare one `progress` parameter to receive the progress event. */
  denoise<T extends DenoiseImage>(inputs: DenoiseInputs<T>, options: PositionalDenoiseOptions<T>): Promise<DenoiseResult<T>>;
  denoise<T extends DenoiseImage>(
    inputs: DenoiseInputs<T>,
    options: DenoiseOptions<T> | PositionalDenoiseOptions<T> = {}
  ): Promise<DenoiseResult<T>> {
    const { signal, profile, scheduling, denoiseAlpha } = options;
    const progress = normalizeProgress(options.progress);
    return new Promise<DenoiseResult<T>>((resolve, reject) => {
      if (signal?.aborted) {
        reject(abortError());
        return;
      }
      let settled = false;
      const settle = () => {
        settled = true;
        signal?.removeEventListener('abort', onAbort);
      };
      // Attached only after `run` is assigned.
      const onAbort = () => {
        if (settled) return;
        settle();
        run.abort();
        reject(abortError());
      };
      const run = this._createRun<T>(
        {
          color: inputs.color, albedo: inputs.albedo, normal: inputs.normal,
          ...normalizeRunOptions(options as PriorityOptions & DenoiseOptions<T>, this._session.defaultPriority),
          progress, scheduling, denoiseAlpha,
          error: (reason) => {
            if (settled) return;
            settle();
            reject(reason);
          }
        },
        profile === true,
        (output, stats, imageProfile) => {
          if (settled) return;
          settle();
          resolve(profile === true && imageProfile ? { output, stats, profile: imageProfile } : { output, stats });
        }
      );
      // Listen before starting: a resident strip workspace calls progress synchronously.
      signal?.addEventListener('abort', onAbort, { once: true });
      run.start();
    });
  }

  /**
   * @deprecated Use `denoise`, which returns a promise and takes an
   * AbortSignal. `tileExecute` keeps its 0.6 callback contract.
   */
  tileExecute<T extends DenoiseImage>(params: TileExecuteParams<T>): () => void {
    warnDeprecated('tileExecute');
    const { color, albedo, normal, denoiseAlpha, scheduling, progress, done, error } = params;
    return this._createRun<T>({
      color, albedo, normal, denoiseAlpha, scheduling, error,
      ...normalizeRunOptions(params as PriorityOptions, this._session.defaultPriority),
      progress: progress && positionalProgress(progress)
    }, false, (output) => done(output)).start();
  }

  private _createRun<T extends DenoiseImage>(
    params: RunParams<T>,
    profileRequested: boolean,
    done: RunComplete<T>
  ) {
    return new DenoiseRun(this._session, params, profileRequested, done);
  }

  dispose() {
    this._session.dispose();
  }
}

/**
 * @internal Constructs a Denoiser whose executors come from `factory`. The
 * library's tests use it to drive the public API with substitute executors.
 */
export function createDenoiserWithBackend(
  factory: DenoiserBackendFactory,
  hostTensors: Map<string, HostTensor>,
  device: GPUDevice,
  opts: DenoiserOptions = {},
  internals: Omit<DenoiserInternals, 'backend'> = {}
) {
  return new Denoiser(hostTensors, device, opts, { ...internals, backend: factory });
}

export default Denoiser;
export { Denoiser };
