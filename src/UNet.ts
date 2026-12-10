import { HostTensor } from './tza.js';
import type { Tile, HDRTransfer } from './process.js';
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
import type { Quality } from './quality.js';
import { normalizeDenoiserOptions, type DenoiserConfig } from './denoiserConfig.js';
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
  /**
   * The model reads albedo and normal images. Defaults to what the weights
   * expect: `true` for 9 input channels, `false` for 3. A value that does not
   * match the weights throws.
   */
  aux?: boolean;
  /** Color is linear HDR. Must match the weights. Defaults to `false`. */
  hdr?: boolean;
  /** HDR transfer function expected by the trained model. Defaults to PU. */
  hdrTransfer?: HDRTransfer;
  /** `auto` selects FP16 when shader-f16 was enabled on the GPUDevice. */
  precision?: NativeUNetPrecisionSetting;
  /** Denoising quality. Defaults to 'high'; 'balanced' and 'fast' currently use the 'high' policy. */
  quality?: Quality;
  /**
   * Default spatial partitioning of each `denoise` call. Defaults to `'auto'`.
   * An explicit value takes precedence over the deprecated `maxTileSize` and
   * `dynamicTile: false`.
   */
  tiling?: Tiling;
  /**
   * GPU time to aim for per submission, in milliseconds, for rectangular
   * tiles and row strips. Defaults to 16.
   */
  targetSubmitMs?: number;
  /**
   * Hard upper bound for a rectangular output tile edge in pixels. Defaults
   * to 512. Setting it disables automatic larger tiles unless `tiling` is
   * given explicitly; row strips are unaffected.
   * @deprecated Use `tiling: { tileSize }` for fixed tiles or
   * `tiling: 'tiles'` to opt out of row strips.
   */
  maxTileSize?: number;
  /**
   * Adaptive tile size. Enabled by default. `false` uses `maxTileSize` for
   * rectangular tiles unless `tiling` is given explicitly; row strips are
   * unaffected. The object fields keep tuning adaptive tiles.
   * @deprecated Use `tiling: { tileSize }` for fixed tiles and
   * `targetSubmitMs` for the time target; `dynamicTile: true` can be removed.
   */
  dynamicTile?: DynamicTileSetting;
  /** Versioned topology descriptor for future/custom OIDN TZA models. */
  modelSpec?: UNetModelSpec;
  /** @experimental Not covered by semver. Takes precedence over the deprecated top-level fields. */
  experimental?: ExperimentalOptions;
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

export type DenoiseProgressCallback<T extends DenoiseImage> = (
  outputData: DenoiseOutput<T>,
  tileData: DenoiseOutput<T> | undefined,
  tile: Tile,
  currentIdx: number,
  totalIdx: number
) => void | Promise<void>;

export type Scheduling = 'animation-frame' | 'event-loop';

export interface DenoiseOptions<T extends DenoiseImage = DenoiseImage> {
  /** Aborting rejects the promise with a DOMException named `AbortError`. */
  signal?: AbortSignal;
  /** Called after each tile or strip is submitted on the GPU or written on the CPU. */
  progress?: DenoiseProgressCallback<T>;
  /** Spatial partitioning. Defaults to `DenoiserOptions.tiling`. */
  tiling?: Tiling;
  /**
   * Per-side context for boundaries shared with another rectangular tile.
   * Defaults to half of the model receptive field rounded up to 16 pixels.
   * Row strips need no overlap and ignore it.
   */
  tileOverlap?: number;
  /** How JavaScript yields between GPU submissions. Defaults to `'event-loop'`. */
  scheduling?: Scheduling;
  /** GPU input only: denoise the alpha channel and pass RGB through. */
  denoiseAlpha?: boolean;
  /** Return per-layer GPU timings. Needs `timestamp-query` and the WGSL engine. */
  profile?: boolean;
}

export interface DenoiseResult<T extends DenoiseImage = DenoiseImage> {
  output: DenoiseOutput<T>;
  stats: DenoiseStats;
  /** Present when `profile: true` was passed and the device can profile. */
  profile?: NativeUNetExecutionProfile;
}

function abortError() {
  return new DOMException('The denoise operation was aborted.', 'AbortError');
}

/**
 * Spatial partitioning of an image.
 * - `'auto'` lets the library choose one tile, row strips or rectangular tiles.
 * - `'none'` processes the whole image at once when it fits the device limits
 *   and otherwise falls back to `'auto'`.
 * - `'tiles'` uses rectangular tiles whose edge adapts between 256 and 512
 *   pixels toward `targetSubmitMs`.
 * - `{ tileSize }` uses fixed rectangular tiles with this output edge in
 *   pixels, aligned down to a multiple of 16 (at least 16).
 */
export type Tiling = 'auto' | 'none' | 'tiles' | { tileSize: number };

/** @deprecated Use `DenoiseStats`. */
export type UNetExecutionStats = DenoiseStats;

export interface DenoiseStats {
  width: number;
  height: number;
  /** Partitioning that ran: one tile, rectangular tiles, or row strips. */
  tiling: 'none' | 'tiles' | 'strips';
  tileCount: number;
  tileColumns: number;
  tileRows: number;
  tileOverlap: number;
  inputPixelCount: number;
  inputShapeCount: number;
  durationMs: number;
  tileTimeMs: {
    min: number;
    median: number;
    mean: number;
    max: number;
  };
}


/** Creates the executors of a denoiser. */
export type DenoiserBackendFactory = (
  device: GPUDevice,
  model: ValidatedUNetModel,
  config: DenoiserConfig
) => DenoiserBackend;

function createBackend(device: GPUDevice, model: ValidatedUNetModel, config: DenoiserConfig): DenoiserBackend {
  if (config.engine === 'webnn') {
    return { webnn: new WebNNUNetExecutor(device, model, { precision: config.precision }) };
  }
  return {
    native: new NativeUNetExecutor(device, model, {
      precision: config.precision,
      quality: config.quality,
      kernel: config.kernel,
      gemm: config.gemm,
      subgroupMatrix: config.subgroupMatrix
    })
  };
}

let backendOverride: DenoiserBackendFactory | undefined;

class Denoiser {
  private _device: GPUDevice;
  private _engine: EngineSetting;
  private _quality: Quality;
  private _session: DenoiseSession;

  constructor(
    hostTensors: Map<string, HostTensor>,
    device: GPUDevice,
    opts: DenoiserOptions = {}
  ) {
    const config = normalizeDenoiserOptions(opts);
    this._engine = config.engine;
    this._quality = config.quality;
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
    const backend = (backendOverride ?? createBackend)(device, validatedModel, config);
    const native = backend.native;
    const autoRoutingKernels = native
      ? (modelSpec === OIDN_UNET_SMALL_SPEC || modelSpec === OIDN_UNET_LARGE_SPEC) &&
        native.precision === 'fp16' && native.kernelSetting === 'auto' &&
        config.gemm === undefined && config.subgroupMatrix === undefined
      : undefined;
    this._session = new DenoiseSession(
      device, validatedModel.spec, validatedModel.inputChannels, aux, config, backend, autoRoutingKernels, deviceLoss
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
      const { controller, fixedTileSize } = session.resolveTiling(1, 1);
      const outputTileEdges = fixedTileSize === undefined
        ? [controller.tileSize, controller.minTileSize]
        : [fixedTileSize];
      await session.webnn.prewarm(
        [...new Set(outputTileEdges)].map((edge) => ({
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
   */
  async prepareForImage(
    width: number,
    height: number,
    options: {
      tileOverlap?: number;
      tiling?: Tiling;
      /** @deprecated Use `tiling`. */
      wholeImage?: boolean;
    } = {}
  ) {
    const session = this._session;
    const resolved = session.resolveTiling(width, height, options.tiling, options.wholeImage);
    const tiling = resolved.mode;
    const plan = planTileGrid(
      width,
      height,
      tiling === 'none'
        ? Math.ceil(Math.max(width, height) / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT
        : resolved.fixedTileSize ?? resolved.controller.tileSize,
      session.resolveTileOverlap(options.tileOverlap)
    );
    const shapes = tileInputShapes(plan);
    const pending = session.automaticTilePreparation;
    if (pending) await pending.catch(() => undefined);
    const size = `${width}x${height}`;
    const executor = session.native;
    const route = session.layeredRoutes.get(size);
    if (tiling === 'auto' && executor && resolved.strips && route !== 'tiles' &&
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

  getRuntimeInfo() {
    const session = this._session;
    const { tiling } = session;
    const native = session.native;
    const executor = session.webnn ?? native!;
    return {
      configuredEngine: this._engine,
      gpuEngine: session.webnn ? 'webnn' as const : 'wgsl' as const,
      precision: executor.precision,
      quality: this._quality,
      aux: session.aux,
      hdr: session.hdr,
      /** Default spatial partitioning of `denoise` calls. */
      tiling: tiling.config.tiling,
      /** GPU time to aim for per submission, in milliseconds. */
      targetSubmitMs: tiling.targetController.targetTileTimeMs,
      kernel: native
        ? {
            configured: native.kernelSetting,
            gemm: native.gemm,
            maxSpatialInputBlocks: native.maxSpatialInputBlocks,
            subgroupsAvailable: native.subgroupsAvailable,
            subgroupMatrix: native.subgroupMatrix
          }
        : undefined,
      webnn: session.webnn?.support,
      resources: executor.getResourceInfo(),
      model: session.modelSpec.id,
      modelFamily: session.modelSpec.family,
      inputChannels: session.inputChannels,
      hdrTransfer: session.hdrTransfer,
      dynamicTile: {
        enabled: tiling.defaultController.enabled,
        currentTileSize: tiling.defaultController.tileSize,
        minTileSize: tiling.defaultController.minTileSize,
        maxTileSize: tiling.defaultController.maxTileSize,
        targetTileTimeMs: tiling.defaultController.targetTileTimeMs
      },
      lastExecution: session.lastExecution,
      activeExecutionCount: session.deviceLoss.activeCount
    };
  }

  /**
   * Captures network GPU timestamps across every tile of the next image.
   * @deprecated Pass `profile: true` to `denoise`; the profile is in its result.
   */
  profileNextExecution() {
    if (!this._session.canProfile()) return false;
    this._session.profileNextImage = true;
    return true;
  }

  /** @deprecated Pass `profile: true` to `denoise`; the profile is in its result. */
  getLastExecutionProfile() {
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
  denoise<T extends DenoiseImage>(
    inputs: DenoiseInputs<T>,
    options: DenoiseOptions<T> = {}
  ): Promise<DenoiseResult<T>> {
    const { signal, profile, progress, tiling, tileOverlap, scheduling, denoiseAlpha } = options;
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
          progress, tiling, tileOverlap, scheduling, denoiseAlpha,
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
   * AbortSignal. `tileExecute` keeps its callback contract.
   */
  tileExecute<T extends DenoiseImage>(params: RunParams<T> & {
    /**
     * @deprecated Use `tiling`. `true` is `tiling: 'none'` and `false` is the
     * default partitioning; `tiling` takes precedence.
     */
    wholeImage?: boolean;
    done: (outputData: DenoiseOutput<T>) => void | Promise<void>;
  }): () => void {
    const { done } = params;
    return this._createRun(params, false, (output) => done(output)).start();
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
  opts: DenoiserOptions = {}
) {
  backendOverride = factory;
  try {
    return new Denoiser(hostTensors, device, opts);
  } finally {
    backendOverride = undefined;
  }
}

export default Denoiser;
export { Denoiser };
