import { HostTensor } from './tza';
import {
  GPUDataProcess,
  Tile,
  avgLogLum,
  hdrTransferFuncCPU,
  hdrTransferFuncInverseCPU,
  type HDRTransfer
} from './process';
import {
  DynamicTileController,
  type DynamicTileSetting,
  planTileGrid,
  type TilePlan,
  type PlannedTile,
  OIDN_TILE_ALIGNMENT
} from './tileScheduler';
import { DefaultGPUTilePlanner, tileInputShapes } from './defaultGPUTilePlanner';
import { WORKGROUP_SIZE } from './WGPUComputePass';
import type { LayeredExecution } from './layeredExecution';
import {
  detectUNetModelSpec,
  OIDN_UNET_LARGE_SPEC,
  OIDN_UNET_SMALL_SPEC,
  validateUNetModel,
  type UNetModelSpec
} from './modelSpec';
import {
  NativeUNetExecutor,
  type NativeSubgroupMatrixOptions,
  type NativeUNetGemmOptions,
  type NativeUNetKernelSetting,
  type NativeUNetExecutionProfile,
  type NativeUNetPrecisionSetting,
  type PreparedLayered
} from './nativeUNet';
import { WebNNUNetExecutor } from './webnnUNet';
import type { Quality } from './quality.js';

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
  /** Denoising quality. Defaults to 'high'; 'balanced' currently aliases 'high'. The 'fast' tier is experimental. */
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
   * Hard upper bound for an output tile edge in pixels. Defaults to 512.
   * Setting it disables row strips and automatic larger tiles unless
   * `tiling` is given explicitly.
   * @deprecated Use `tiling: { tileSize }` for fixed tiles or
   * `tiling: 'tiles'` to opt out of row strips.
   */
  maxTileSize?: number;
  /**
   * Adaptive tile size. Enabled by default. `false` always uses
   * `maxTileSize` for deterministic rectangular tiling unless `tiling` is
   * given explicitly. The object fields keep tuning adaptive tiles.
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

/** Upper bound on waiting for a display frame between tiles. */
const ANIMATION_FRAME_FALLBACK_MS = 100;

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
   * Per-side context for boundaries shared with another tile. Defaults to
   * half of the model receptive field rounded up to 16 pixels.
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

interface ExecuteParams<T extends DenoiseImage> extends DenoiseInputs<T> {
  denoiseAlpha?: boolean;
  tiling?: Tiling;
  wholeImage?: boolean;
  tileOverlap?: number;
  scheduling?: Scheduling;
  progress?: DenoiseProgressCallback<T>;
  error?: (reason: unknown) => void | Promise<void>;
}

type ExecutionComplete<T extends DenoiseImage> = (
  output: DenoiseOutput<T>,
  stats: DenoiseStats,
  profile: NativeUNetExecutionProfile | undefined
) => void | Promise<void>;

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

interface ResolvedTiling {
  mode: 'auto' | 'none' | 'tiles';
  /** Set for `{ tileSize }`: aligned fixed output tile edge. */
  fixedTileSize?: number;
  controller: DynamicTileController;
  preferLarger: boolean;
}

function validateTiling(tiling: unknown): asserts tiling is Tiling {
  if (tiling === 'auto' || tiling === 'none' || tiling === 'tiles') return;
  if (typeof tiling === 'object' && tiling !== null) {
    const { tileSize } = tiling as { tileSize?: unknown };
    if (typeof tileSize === 'number' && Number.isInteger(tileSize) && tileSize > 0) return;
  }
  throw new Error(`Unsupported tiling: ${JSON.stringify(tiling)}`);
}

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

function roundUp(a: number, b: number) {
  return Math.ceil(a / b) * b;
}

function isGPUImageData(
  data: ImageData | GPUImageData | HDRImageData
): data is GPUImageData {
  return data.data instanceof GPUBuffer || data.data instanceof GPUTexture;
}

class Denoiser {
  private _device: GPUDevice;

  private _aux;
  private _hdr;
  private _hdrTransfer: HDRTransfer;

  private _dataProcessGPU?: GPUDataProcess;
  private _nativeExecutor?: NativeUNetExecutor;
  private _webNNExecutor?: WebNNUNetExecutor;
  private _modelSpec: UNetModelSpec;
  private _inputChannels: number;
  private _engine: EngineSetting;
  private _quality: Quality;
  private _defaultTiling: Tiling = 'auto';

  /** Tile sizing for runs without an explicit `tiling`; honors the deprecated options. */
  private _dynamicTileController: DynamicTileController;
  /** Adaptive 512 px tiling for explicit `tiling` when deprecated options changed the default. */
  private _tilingTileController?: DynamicTileController;
  private _defaultTilingExplicit = false;
  private _preferLargerGPUTiles = false;
  /** Automatic routing eligibility ignoring `maxTileSize` and `dynamicTile: false`. */
  private _autoRoutingKernels?: boolean;
  private _defaultGPUTilePlanner?: DefaultGPUTilePlanner;
  private _defaultGPUWorkspace?: { size: string; version: number; conversion?: GPUDataProcess };
  private _layeredRoutes = new Map<string, 'tiles' | 'strips'>();
  private _automaticTilePreparation?: Promise<unknown>;
  private _layeredInUse = false;
  private _lastExecution?: DenoiseStats;
  private _profileNextImage = false;
  private _lastImageProfile?: NativeUNetExecutionProfile;
  private _activeExecutionFailures = new Set<(reason: unknown) => void>();
  private _deviceLostObserved = false;
  private _deviceLostSettled = false;
  private _deviceLostReason: unknown;

  constructor(
    hostTensors: Map<string, HostTensor>,
    device: GPUDevice,
    opts: DenoiserOptions = {}
  ) {
    const experimental = opts.experimental ?? {};
    const engine = experimental.engine ?? opts.engine;
    const kernel = experimental.kernel ?? opts.kernel;
    const gemm = experimental.gemm ?? opts.gemm;
    const subgroupMatrix = experimental.subgroupMatrix ?? opts.subgroupMatrix;
    this._hdr = opts.hdr || false;
    this._hdrTransfer = opts.hdrTransfer ?? 'pu';
    this._engine = engine ?? 'auto';
    this._quality = opts.quality ?? 'high';
    this._defaultTiling = opts.tiling ?? 'auto';
    this._defaultTilingExplicit = opts.tiling !== undefined;
    if (this._quality !== 'high' && this._quality !== 'balanced' && this._quality !== 'fast') {
      throw new Error(`Unsupported quality: ${this._quality}`);
    }
    validateTiling(this._defaultTiling);
    const modelSpec = opts.modelSpec ?? detectUNetModelSpec(hostTensors);
    const validatedModel = validateUNetModel(hostTensors, modelSpec);
    this._modelSpec = validatedModel.spec;
    this._inputChannels = validatedModel.inputChannels;

    // Infer aux from the weights unless it was given explicitly.
    this._aux = opts.aux ?? validatedModel.inputChannels === 9;
    const expectedInputChannels = this._aux ? 9 : 3;
    if (validatedModel.inputChannels !== expectedInputChannels) {
      throw new Error(
        `OIDN model expects ${validatedModel.inputChannels} input channels, ` +
          `but aux=${this._aux} provides ${expectedInputChannels}`
      );
    }

    // targetSubmitMs replaces the deprecated dynamicTile.targetTileTimeMs.
    const adaptiveTile = {
      ...(typeof opts.dynamicTile === 'object' ? opts.dynamicTile : {}),
      ...(opts.targetSubmitMs !== undefined ? { targetTileTimeMs: opts.targetSubmitMs } : {})
    };
    const legacyFixedTiling = opts.maxTileSize !== undefined || opts.dynamicTile === false;
    this._dynamicTileController = new DynamicTileController(
      opts.maxTileSize ?? 512,
      opts.dynamicTile === false ? false : adaptiveTile
    );
    if (legacyFixedTiling) this._tilingTileController = new DynamicTileController(512, adaptiveTile);

    this._device = device;
    this._observeDeviceLoss();
    if (this._engine === 'webnn') {
      this._webNNExecutor = new WebNNUNetExecutor(
        this._device,
        validatedModel,
        { precision: opts.precision }
      );
    } else {
      this._nativeExecutor = new NativeUNetExecutor(
        this._device,
        validatedModel,
        {
          precision: opts.precision,
          quality: this._quality,
          kernel,
          gemm,
          subgroupMatrix
        }
      );
      this._autoRoutingKernels = (modelSpec === OIDN_UNET_SMALL_SPEC || modelSpec === OIDN_UNET_LARGE_SPEC) &&
        this._nativeExecutor.precision === 'fp16' && this._nativeExecutor.kernelSetting === 'auto' &&
        gemm === undefined && subgroupMatrix === undefined;
      this._preferLargerGPUTiles = this._autoRoutingKernels && !legacyFixedTiling;
    }
  }

  private _isWarmGPUTileWorkspace(size: string, version: number) {
    const workspace = this._defaultGPUWorkspace;
    return workspace?.size === size && workspace.version === version && workspace.conversion === this._dataProcessGPU;
  }

  /**
   * Resolves the partitioning of one run. An explicit `tiling` (per call or
   * as the default) ignores the deprecated `maxTileSize` and
   * `dynamicTile: false`; the deprecated `wholeImage` alias does not.
   */
  private _resolveTiling(width: number, height: number, tiling?: Tiling, wholeImage?: boolean): ResolvedTiling {
    if (tiling !== undefined) validateTiling(tiling);
    const explicit = tiling !== undefined || (wholeImage === undefined && this._defaultTilingExplicit === true);
    const requested = tiling ??
      (wholeImage === undefined ? this._defaultTiling ?? 'auto' : wholeImage ? 'none' : 'tiles');
    const controller = explicit
      ? this._tilingTileController ?? this._dynamicTileController
      : this._dynamicTileController;
    if (typeof requested === 'object') {
      const fixedTileSize = Math.max(OIDN_TILE_ALIGNMENT,
        Math.floor(requested.tileSize / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT);
      return { mode: 'tiles', fixedTileSize, controller, preferLarger: false };
    }
    const preferLarger = explicit ? this._autoRoutingKernels ?? this._preferLargerGPUTiles : this._preferLargerGPUTiles;
    const mode = requested !== 'none' || this._wholeImageFits(width, height) ? requested : 'auto';
    return { mode, controller, preferLarger };
  }

  /** Checks one whole-image tile against the device's buffer and dispatch limits. */
  private _wholeImageFits(width: number, height: number) {
    const executor = this._nativeExecutor;
    if (!executor) return true;
    const limits = this._device.limits;
    const bufferLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    const dispatchLimit = limits.maxComputeWorkgroupsPerDimension;
    if (width * height * 16 > bufferLimit) return false;
    const alignedWidth = roundUp(width, OIDN_TILE_ALIGNMENT);
    const alignedHeight = roundUp(height, OIDN_TILE_ALIGNMENT);
    if (Math.ceil(Math.max(alignedWidth, alignedHeight) / WORKGROUP_SIZE) > dispatchLimit) return false;
    const footprint = executor.tileFootprint(alignedWidth, alignedHeight);
    return !footprint || (footprint.largestStorageBuffer <= bufferLimit && footprint.maxWorkgroups <= dispatchLimit);
  }

  private async _activateLayeredNow(
    executor: NativeUNetExecutor,
    width: number,
    height: number,
    hdr: boolean,
    isActive: () => boolean
  ) {
    const isCurrent = () => isActive() && !this._deviceLostSettled;
    let prepared: PreparedLayered | undefined;
    try {
      prepared = await executor.prepareLayered(width, height, hdr, this._hdrTransfer, isCurrent, [],
        () => this._dataProcessGPU?.bufferBytes() ?? 0);
    } catch {
      return undefined;
    }
    if (!prepared) return undefined;
    if (!isCurrent()) {
      if ('workspace' in prepared) prepared.workspace.dispose();
      return undefined;
    }
    this._defaultGPUWorkspace = undefined;
    return executor.activateLayered(prepared, isCurrent, () => {
      this._dataProcessGPU?.dispose();
      this._dataProcessGPU = undefined;
    });
  }

  getDevice() {
    return this._device;
  }

  /** Completes backend compilation before first interactive use. */
  async prepare() {
    if (this._webNNExecutor) {
      await this._webNNExecutor.prepare();
      const overlap = roundUp(
        this._modelSpec.receptiveField / 2,
        OIDN_TILE_ALIGNMENT
      );
      const { controller, fixedTileSize } = this._resolveTiling(1, 1);
      const outputTileEdges = fixedTileSize === undefined
        ? [controller.tileSize, controller.minTileSize]
        : [fixedTileSize];
      await this._webNNExecutor.prewarm(
        [...new Set(outputTileEdges)].map((edge) => ({
          width: edge + 2 * overlap,
          height: edge + 2 * overlap
        }))
      );
      return;
    }
    await this._nativeExecutor!.prepare();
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
    const resolved = this._resolveTiling(width, height, options.tiling, options.wholeImage);
    const tiling = resolved.mode;
    const defaultTileOverlap = roundUp(
      this._modelSpec.receptiveField / 2,
      OIDN_TILE_ALIGNMENT
    );
    const resolvedTileOverlap = options.tileOverlap === undefined
      ? defaultTileOverlap
      : roundUp(Math.max(0, options.tileOverlap), OIDN_TILE_ALIGNMENT);
    const plan = planTileGrid(
      width,
      height,
      tiling === 'none'
        ? roundUp(Math.max(width, height), OIDN_TILE_ALIGNMENT)
        : resolved.fixedTileSize ?? resolved.controller.tileSize,
      resolvedTileOverlap
    );
    const shapes = tileInputShapes(plan);
    const pending = this._automaticTilePreparation;
    if (pending) await pending.catch(() => undefined);
    const size = `${width}x${height}`;
    const executor = this._nativeExecutor;
    const route = this._layeredRoutes.get(size);
    if (tiling === 'auto' && options.tileOverlap === undefined && executor &&
        resolved.preferLarger && route !== 'tiles' && !this._layeredInUse &&
        (executor.subgroupsAvailable || this._modelSpec === OIDN_UNET_LARGE_SPEC) && plan.tiles.length > 1) {
      // Matches the automatic route that GPUBuffer inputs take on their first frame.
      if (executor.currentLayered(width, height)) return;
      const layered = await this._activateLayeredNow(executor, width, height, !!this._hdr, () => true);
      this._layeredRoutes.set(size, layered ? 'strips' : 'tiles');
      if (layered) return;
    }
    const retired = this._layeredInUse ? undefined : this._nativeExecutor?.retireLayered?.();
    if (retired) await retired;
    await this._webNNExecutor?.prewarm(shapes);
    this._nativeExecutor?.prewarm(shapes);
  }

  getRuntimeInfo() {
    return {
      configuredEngine: this._engine,
      gpuEngine: this._webNNExecutor ? 'webnn' as const : 'wgsl' as const,
      precision: (this._webNNExecutor ?? this._nativeExecutor!).precision,
      quality: this._quality,
      aux: this._aux,
      hdr: this._hdr,
      /** Default spatial partitioning of `denoise` calls. */
      tiling: this._defaultTiling ?? 'auto',
      /** GPU time to aim for per submission, in milliseconds. */
      targetSubmitMs: (this._tilingTileController ?? this._dynamicTileController).targetTileTimeMs,
      kernel: this._nativeExecutor
        ? {
            configured: this._nativeExecutor.kernelSetting,
            gemm: this._nativeExecutor.gemm,
            maxSpatialInputBlocks: this._nativeExecutor.maxSpatialInputBlocks,
            subgroupsAvailable: this._nativeExecutor.subgroupsAvailable,
            subgroupMatrix: this._nativeExecutor.subgroupMatrix
          }
        : undefined,
      webnn: this._webNNExecutor?.support,
      resources: (
        this._webNNExecutor ?? this._nativeExecutor!
      ).getResourceInfo(),
      model: this._modelSpec.id,
      modelFamily: this._modelSpec.family,
      inputChannels: this._inputChannels,
      hdrTransfer: this._hdrTransfer,
      dynamicTile: {
        enabled: this._dynamicTileController.enabled,
        currentTileSize: this._dynamicTileController.tileSize,
        minTileSize: this._dynamicTileController.minTileSize,
        maxTileSize: this._dynamicTileController.maxTileSize,
        targetTileTimeMs: this._dynamicTileController.targetTileTimeMs
      },
      lastExecution: this._lastExecution,
      activeExecutionCount: this._activeExecutionFailures.size
    };
  }

  private _observeDeviceLoss() {
    // Object.create-based embedders/tests can bypass field initializers.
    this._activeExecutionFailures ??= new Set();
    if (this._deviceLostObserved) return;
    this._deviceLostObserved = true;
    const deviceLost = (this._device as GPUDevice & {
      lost?: Promise<GPUDeviceLostInfo>;
    }).lost;
    if (!deviceLost) return;
    const failAll = (reason: unknown) => {
      if (this._deviceLostSettled) return;
      this._deviceLostSettled = true;
      this._deviceLostReason = reason;
      const active = [...this._activeExecutionFailures];
      this._activeExecutionFailures.clear();
      for (const fail of active) fail(reason);
    };
    void deviceLost.then(
      (info) => failAll(new Error(`WebGPU device lost: ${info.message}`)),
      failAll
    );
  }

  private _registerExecutionFailure(fail: (reason: unknown) => void) {
    this._observeDeviceLoss();
    this._activeExecutionFailures.add(fail);
    if (this._deviceLostSettled) {
      this._activeExecutionFailures.delete(fail);
      queueMicrotask(() => fail(this._deviceLostReason));
    }
    return () => this._activeExecutionFailures.delete(fail);
  }

  private _canProfile() {
    return !!this._nativeExecutor && !!this._device.features?.has('timestamp-query');
  }

  /**
   * Captures network GPU timestamps across every tile of the next image.
   * @deprecated Pass `profile: true` to `denoise`; the profile is in its result.
   */
  profileNextExecution() {
    if (!this._canProfile()) return false;
    this._profileNextImage = true;
    return true;
  }

  /** @deprecated Pass `profile: true` to `denoise`; the profile is in its result. */
  getLastExecutionProfile() {
    return this._lastImageProfile ? Promise.resolve(this._lastImageProfile) : undefined;
  }

  private _processImageData(
    color: ImageData | HDRImageData,
    albedo: ImageData | HDRImageData | undefined,
    normal: ImageData | HDRImageData | undefined,
    isHDR: boolean
  ) {
    const rawData = color.data;
    const pixelsCount = rawData.length / 4;
    const channels = this._aux ? 9 : 3;
    const tensorData = new Float32Array(pixelsCount * channels);

    if ((albedo && !normal) || (normal && !albedo)) {
      throw new Error('Normal map and albedo map are both required');
    }
    if (albedo && normal) {
      if (
        albedo.width !== normal.width ||
        albedo.height !== normal.height ||
        color.width !== albedo.width ||
        color.height !== albedo.height
      ) {
        throw new Error('Image size mismatch');
      }
    }

    const albedoData = albedo?.data;
    const normalData = normal?.data;
    // Each guide can be an 8-bit image or normalized float RGBA,
    // independently of the color image's HDR setting and the other guide.
    const albedoDivisor = albedoData instanceof Float32Array ? 1 : 255;
    const normalDivisor = normalData instanceof Float32Array ? 1 : 255;
    for (let i = 0; i < rawData.length; i += 4) {
      const i2 = (i / 4) * channels;

      for (let c = 0; c < 3; c++) {
        if (isHDR) {
          tensorData[i2 + c] = rawData[i + c];
        } else {
          tensorData[i2 + c] = rawData[i + c] / 255;
        }
        if (albedoData) {
          tensorData[i2 + c + 3] = albedoData[i + c] / albedoDivisor;
        }
        if (normalData) {
          tensorData[i2 + c + 6] = normalData[i + c] / normalDivisor;
        }
      }
    }

    return tensorData;
  }

  private _processCPUTile(
    data: Float32Array,
    channels: number,
    srcTile: Tile,
    width: number,
    height: number,
    isHDR: boolean,
    inputScale: number
  ) {
    // The planner keeps the tile origin in the image and pads on the right or bottom.
    const validWidth = Math.min(srcTile.width, width - srcTile.x);
    const validHeight = Math.min(srcTile.height, height - srcTile.y);
    const rowLength = validWidth * channels;
    let tileData = new Float32Array(rowLength * validHeight);
    for (let y = 0; y < validHeight; y++) {
      const start = ((y + srcTile.y) * width + srcTile.x) * channels;
      tileData.set(data.subarray(start, start + rowLength), y * rowLength);
    }

    if (isHDR) {
      tileData = hdrTransferFuncCPU({
        data: tileData,
        channels,
        inputScale,
        transfer: this._hdrTransfer
      });
    }

    if (validWidth !== srcTile.width || validHeight !== srcTile.height) {
      const stride = srcTile.width * channels;
      const padded = new Float32Array(stride * srcTile.height);
      for (let y = 0; y < validHeight; y++) {
        const start = y * rowLength;
        padded.set(tileData.subarray(start, start + rowLength), y * stride);
      }
      tileData = padded;
    }
    return tileData;
  }

  private _writeTile(
    imageData: ImageData | HDRImageData,
    srcTile: Tile,
    dstTile: Tile,
    srcTileData: Float32Array,
    srcWidth: number,
    isHDR: boolean
  ) {
    const { data: outImageData, width } = imageData;
    const dx = dstTile.x - srcTile.x;
    const dy = dstTile.y - srcTile.y;
    for (let y = 0; y < dstTile.height; y++) {
      for (let x = 0; x < dstTile.width; x++) {
        const i1 = ((y + dy) * srcWidth + x + dx) * 3;
        const i2 = ((y + dstTile.y) * width + (x + dstTile.x)) * 4;

        for (let c = 0; c < 3; c++) {
          if (isHDR) {
            outImageData[i2 + c] = srcTileData[i1 + c];
          } else {
            outImageData[i2 + c] = Math.min(
              Math.max(srcTileData[i1 + c] * 255, 0),
              255
            );
          }
        }
        imageData.data[i2 + 3] = isHDR ? 1 : 255;
      }
    }
  }

  private async _executeTile(
    inputData:
      | Float32Array
      | {
          color: GPUBuffer | GPUTexture;
          // TODO optional
          albedo?: GPUBuffer | GPUTexture;
          normal?: GPUBuffer | GPUTexture;
        },
    outputTileData: ImageData | HDRImageData | undefined,
    outputImageData: ImageData | HDRImageData | undefined,
    tile: PlannedTile,
    copyInput: boolean,
    width: number,
    height: number,
    isHDR: boolean,
    denoiseAlpha: boolean | undefined,
    inputScale: number
  ) {
    const channels = this._aux ? 9 : 3;
    const srcTile = new Tile(
      tile.input.x,
      tile.input.y,
      tile.input.width,
      tile.input.height
    );
    const dstTile = new Tile(
      tile.output.x,
      tile.output.y,
      tile.output.width,
      tile.output.height
    );
    const srcTileWidth = srcTile.width;
    const srcTileHeight = srcTile.height;

    const device = this._device;

    if (!(inputData instanceof Float32Array)) {
      const dataProcessGPU = this._dataProcessGPU ??= new GPUDataProcess(
        device,
        isHDR,
        this._hdrTransfer
      );
      const nativeExecutor = this._nativeExecutor;
      const encoder = nativeExecutor ? device.createCommandEncoder({ label: 'oidn/tile' }) : undefined;
      const { color, albedo, normal } = inputData;
      dataProcessGPU.setImageSize(width, height);
      dataProcessGPU.setInputTile(srcTile);
      if (copyInput) {
        // Initialize the areas that later tiles will replace.
        dataProcessGPU.copyInputDataToOutput(color, encoder);
      }

      let inputBuffers: GPUBuffer[] | undefined;
      if (nativeExecutor && encoder && color instanceof GPUBuffer &&
          (!this._aux || (albedo instanceof GPUBuffer && normal instanceof GPUBuffer))) {
        dataProcessGPU.forwardPacked(
          encoder,
          this._aux ? [color, albedo as GPUBuffer, normal as GPUBuffer] : [color],
          nativeExecutor.packedInputBuffer(srcTileWidth, srcTileHeight) as unknown as GPUBuffer,
          nativeExecutor.precision,
          width,
          height,
          srcTile,
          denoiseAlpha
        );
      } else {
        const processed = dataProcessGPU.forward(
          width, height, srcTile, color,
          this._aux ? albedo : undefined,
          this._aux ? normal : undefined,
          denoiseAlpha,
          encoder
        );
        inputBuffers = this._aux
          ? [processed.color, processed.albedo!, processed.normal!]
          : [processed.color];
      }

      if (nativeExecutor && encoder) {
        dataProcessGPU.setOutputTile(dstTile, srcTile);
        return nativeExecutor.executeTile(
          encoder, inputBuffers, srcTileWidth, srcTileHeight,
          (networkOutput) => dataProcessGPU.inverse(networkOutput, color, encoder)
        );
      }

      const networkOutput = await this._webNNExecutor!.execute(inputBuffers!, srcTileWidth, srcTileHeight);
      dataProcessGPU.setOutputTile(dstTile, srcTile);
      return dataProcessGPU.inverse(networkOutput, color);
    }

    const tileData = this._processCPUTile(inputData, channels, srcTile, width, height, isHDR, inputScale);
    let denoisedData = await (this._webNNExecutor ?? this._nativeExecutor!).executeCPU(
      tileData,
      srcTileWidth,
      srcTileHeight
    );
    if (isHDR) {
      denoisedData = hdrTransferFuncInverseCPU({
        data: denoisedData,
        channels: 3,
        inputScale,
        transfer: this._hdrTransfer
      });
    }

    this._writeTile(
      outputImageData!,
      srcTile,
      dstTile,
      denoisedData,
      srcTile.width,
      isHDR
    );

    for (let y = 0; y < dstTile.height; y++) {
      for (let x = 0; x < dstTile.width; x++) {
        const i1 = (y * dstTile.width + x) * 4;
        const i2 = ((y + dstTile.y) * width + (x + dstTile.x)) * 4;
        for (let c = 0; c < 4; c++) {
          outputTileData!.data[i1 + c] = outputImageData!.data[i2 + c];
        }
      }
    }
    return undefined;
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
      const onAbort = () => {
        if (settled) return;
        settled = true;
        abort();
        reject(abortError());
      };
      const settle = () => {
        settled = true;
        signal?.removeEventListener('abort', onAbort);
      };
      const abort = this._execute<T>(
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
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }

  /**
   * @deprecated Use `denoise`, which returns a promise and takes an
   * AbortSignal. `tileExecute` keeps its callback contract.
   */
  tileExecute<T extends DenoiseImage>(params: ExecuteParams<T> & {
    /**
     * @deprecated Use `tiling`. `true` is `tiling: 'none'` and `false` is
     * `tiling: 'tiles'`; `tiling` takes precedence.
     */
    wholeImage?: boolean;
    done: (outputData: DenoiseOutput<T>) => void | Promise<void>;
  }): () => void {
    const { done } = params;
    return this._execute(params, false, (output) => done(output));
  }

  private _execute<T extends DenoiseImage>(
    {
      color,
      albedo,
      normal,
      progress,
      denoiseAlpha,
      tileOverlap,
      tiling: requestedTiling,
      wholeImage,
      scheduling = 'event-loop',
      error
    }: ExecuteParams<T>,
    profileRequested: boolean,
    done: ExecutionComplete<T>
  ): () => void {
    if (this._aux && (!albedo || !normal)) {
      throw new Error('Normal map and albedo map are both required');
    }

    if (!this._aux) {
      if (albedo || normal) {
        throw new Error('Normal map and albedo map are not required');
      }
    }

    const width = color.width;
    const height = color.height;
    const imageSize = `${width}x${height}`;
    const resolvedTiling = this._resolveTiling(width, height, requestedTiling, wholeImage);
    const tileController = resolvedTiling.controller;
    const fixedTileSize = resolvedTiling.fixedTileSize;
    const adaptiveTileSize = fixedTileSize ?? tileController.tileSize;
    // The planner aligns the maximum down, so round up to keep one tile.
    const tiling = resolvedTiling.mode;
    const requestedTileSize = tiling === 'none'
      ? roundUp(Math.max(width, height), OIDN_TILE_ALIGNMENT)
      : adaptiveTileSize;
    const defaultTileOverlap = roundUp(
      this._modelSpec.receptiveField / 2,
      OIDN_TILE_ALIGNMENT
    );
    const resolvedTileOverlap = tileOverlap === undefined
      ? defaultTileOverlap
      : roundUp(Math.max(0, tileOverlap), OIDN_TILE_ALIGNMENT);
    const fallbackPlan = planTileGrid(
      width,
      height,
      requestedTileSize,
      resolvedTileOverlap
    );
    let plan = fallbackPlan;
    let defaultPlanner: DefaultGPUTilePlanner | undefined;
    if (resolvedTiling.preferLarger && tiling === 'auto' && tileOverlap === undefined && !denoiseAlpha) {
      const limits = this._device.limits;
      const bufferLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
      if ([color, albedo, normal].every((image) =>
        image === undefined || (image.data instanceof GPUBuffer && image.data.size <= bufferLimit)
      )) {
        const previous = this._defaultGPUTilePlanner;
        defaultPlanner = previous?.width === width && previous.height === height
          ? previous : new DefaultGPUTilePlanner(width, height);
      }
    }
    this._defaultGPUTilePlanner = defaultPlanner;

    // TODO should fixed to be hdr when the denoiser is created.
    // weights of hdr and ldr is different

    const hdr = this._hdr || false;
    let rawData: Float32Array;
    let inputScale = 1;
    if (!isGPUImageData(color)) {
      rawData = this._processImageData(
        color,
        albedo as ImageData | HDRImageData | undefined,
        normal as ImageData | HDRImageData | undefined,
        hdr
      );
      if (hdr) {
        const channels = this._aux ? 9 : 3;
        inputScale = avgLogLum({ data: rawData.subarray(0, width * height * channels), channels });
      }
    }
    function makeImageData(width: number, height: number) {
      return hdr
        ? {
            data: new Float32Array(width * height * 4),
            width,
            height
          }
        : new ImageData(width, height);
    }

    const outputImageData = isGPUImageData(color)
      ? undefined
      : makeImageData(width, height);

    type ExecutionState = 'active' | 'aborted' | 'settled';
    let state: ExecutionState = 'active';
    let scheduledTimer: ReturnType<typeof setTimeout> | undefined;
    let scheduledAnimationFrame: number | undefined;
    let resumeLayered: (() => void) | undefined;
    let unregisterDeviceLoss = () => false;

    const now = () =>
      typeof performance === 'undefined' ? Date.now() : performance.now();
    const executionStartTime = now();
    const tileTimesMs: number[] = [];
    const profileImage = this._profileNextImage === true || (profileRequested && this._canProfile());
    this._profileNextImage = false;
    let imageProfile: NativeUNetExecutionProfile | undefined;
    const layerTimes = new Map<string, number>();
    const cancelScheduledTile = () => {
      if (scheduledTimer !== undefined) {
        clearTimeout(scheduledTimer);
        scheduledTimer = undefined;
      }
      if (
        scheduledAnimationFrame !== undefined &&
        typeof cancelAnimationFrame !== 'undefined'
      ) {
        cancelAnimationFrame(scheduledAnimationFrame);
        scheduledAnimationFrame = undefined;
      }
      resumeLayered?.();
      resumeLayered = undefined;
    };
    const reportCallbackFailure = (reason: unknown) => {
      // An error callback is the terminal observer and cannot report its own
      // failure through the same channel. Keep that failure handled.
      console.error('OIDN error callback failed', reason);
    };
    const settleError = (reason: unknown) => {
      if (state !== 'active') return;
      state = 'settled';
      cancelScheduledTile();
      unregisterDeviceLoss();
      if (error) {
        try {
          void Promise.resolve(error(reason)).catch(reportCallbackFailure);
        } catch (callbackReason) {
          reportCallbackFailure(callbackReason);
        }
      } else {
        console.error('OIDN execution failed', reason);
      }
    };
    const scheduleNextTile = (callback: () => void) => {
      if (
        scheduling === 'event-loop' ||
        typeof requestAnimationFrame === 'undefined'
      ) {
        scheduledTimer = setTimeout(() => {
          scheduledTimer = undefined;
          callback();
        }, 0);
      } else {
        // Hidden documents pause requestAnimationFrame. Race it against a
        // timer so animation-frame scheduling still completes in background
        // tabs, minimized windows, and offscreen iframes.
        const run = () => {
          cancelScheduledTile();
          callback();
        };
        scheduledAnimationFrame = requestAnimationFrame(run);
        scheduledTimer = setTimeout(run, ANIMATION_FRAME_FALLBACK_MS);
      }
    };

    const executeTile = async (tileIndex: number) => {
      if (state !== 'active') {
        return;
      }
      const tile = plan.tiles[tileIndex];
      const outputTileData = isGPUImageData(color)
        ? undefined
        : makeImageData(tile.output.width, tile.output.height);
      const tileStartTime = now();
      if (profileImage) this._nativeExecutor!.profileNextExecution();
      const resGPUBuffer = await this._executeTile(
        isGPUImageData(color)
          ? {
              color: color.data,
              albedo: (albedo as GPUImageData | undefined)?.data,
              normal: (normal as GPUImageData | undefined)?.data
            }
          : rawData,
        outputTileData,
        outputImageData,
        tile,
        tileIndex === 0 && plan.tiles.length > 1,
        width,
        height,
        hdr,
        denoiseAlpha,
        inputScale
      );
      if (state !== 'active') return;
      // Fence this tile before progress can submit work that consumes its
      // output. That work can stay queued while denoising completes.
      const gpuDone = this._device.queue.onSubmittedWorkDone().then(now);
      void gpuDone.catch(() => undefined);
      if (profileImage) {
        const profile = await this._nativeExecutor!.getLastExecutionProfile();
        for (const layer of profile?.layers ?? []) {
          layerTimes.set(layer.id, (layerTimes.get(layer.id) ?? 0) + layer.durationMs);
        }
      }
      if (state !== 'active') return;
      const output = outputImageData || {
        data: resGPUBuffer,
        width,
        height
      };
      if (progress) {
        await progress(
          output as any,
          // Is undefined if using webgpu buffer
          outputTileData as any,
          new Tile(
            tile.output.x,
            tile.output.y,
            tile.output.width,
            tile.output.height
          ),
          tileIndex,
          plan.tiles.length
        );
      }
      if (state !== 'active') return;

      const hasNextTile = tileIndex + 1 < plan.tiles.length;
      const gpuDoneTime = await gpuDone;
      tileTimesMs.push(gpuDoneTime - tileStartTime);
      if (state !== 'active') return;

      if (hasNextTile) {
        scheduleNextTile(() => {
          if (state !== 'active') return;
          void executeTile(tileIndex + 1).catch(settleError);
        });
      } else {
        const sortedTileTimes = [...tileTimesMs].sort((a, b) => a - b);
        const middle = Math.floor(sortedTileTimes.length / 2);
        const medianTileTime = sortedTileTimes.length % 2
          ? sortedTileTimes[middle]
          : (sortedTileTimes[middle - 1] + sortedTileTimes[middle]) / 2;
        const stats: DenoiseStats = this._lastExecution = {
          width,
          height,
          tiling: plan.tiles.length === 1 ? 'none' : 'tiles',
          tileCount: plan.tiles.length,
          tileColumns: plan.columns,
          tileRows: plan.rows,
          tileOverlap: plan.overlap,
          inputPixelCount: plan.inputPixelCount,
          inputShapeCount: plan.inputShapeCount,
          durationMs: now() - executionStartTime,
          tileTimeMs: {
            min: sortedTileTimes[0],
            median: medianTileTime,
            mean:
              sortedTileTimes.reduce((sum, value) => sum + value, 0) /
              sortedTileTimes.length,
            max: sortedTileTimes[sortedTileTimes.length - 1]
          }
        };
        // Adapt only from complete executions. Cancelled work is commonly
        // contending with interactive rendering and is not representative.
        let coldWorkspace = false;
        if (defaultPlanner && defaultPlanner === this._defaultGPUTilePlanner) {
          const version = this._nativeExecutor!.tileWorkspaceVersion;
          const conversion = this._dataProcessGPU;
          coldWorkspace = !this._isWarmGPUTileWorkspace(imageSize, version);
          this._defaultGPUWorkspace = { size: imageSize, version, conversion };
          if (coldWorkspace || !profileImage) defaultPlanner.observe(plan, tileTimesMs, coldWorkspace);
        } else {
          this._defaultGPUWorkspace = undefined;
        }
        if (!coldWorkspace && !profileImage && plan === fallbackPlan && plan.tiles.length > 1 &&
            fixedTileSize === undefined && tileController.enabled) {
          tileController.observe(tileTimesMs);
        }
        // GPU inference is complete; device loss can no longer affect this
        // execution. Deregister before the user callback resolves so a
        // completed execution never remains retained by the device watcher.
        unregisterDeviceLoss();
        if (profileImage) {
          const layers = [...layerTimes].map(([id, durationMs]) => ({ id, durationMs }));
          imageProfile = this._lastImageProfile = {
            totalMs: layers.reduce((sum, layer) => sum + layer.durationMs, 0), layers
          };
        }
        await done(output as DenoiseOutput<T>, stats, imageProfile);
        if (state === 'active') {
          state = 'settled';
        }
      }
    };

    const runLayered = async (layered: LayeredExecution) => {
      const inputBuffers = [color.data, albedo?.data, normal?.data].filter(
        (buffer): buffer is GPUBuffer => buffer instanceof GPUBuffer
      );
      this._layeredInUse = true;
      const output = { data: layered.output, width, height };
      let profile: ReturnType<LayeredExecution['createProfile']> | undefined;
      let stats: DenoiseStats;
      try {
        if (profileImage) profile = layered.createProfile();
        const jobs = layered.plan.jobs;
        const stripeCount = jobs.filter(({ kind }) => kind === 'output').length;
        let stripe = 0;
        for (let first = 0; first < jobs.length;) {
          if (state !== 'active') return;
          const batch = layered.nextBatch(first, tileController.targetTileTimeMs);
          const start = now();
          layered.submit(inputBuffers, first, batch.end, first === 0 && !!progress, profile);
          const gpuDone = this._device.queue.onSubmittedWorkDone().then(now);
          void gpuDone.catch(() => undefined);
          if (progress) for (const job of jobs.slice(first, batch.end)) {
            if (state !== 'active') return;
            if (job.kind !== 'output') continue;
            const { start, end } = job.rows;
            await progress(output as any, undefined, new Tile(0, start, width, end - start), stripe++, stripeCount);
          }
          const duration = await gpuDone - start;
          tileTimesMs.push(duration);
          if (!profileImage && state === 'active') layered.observeBatch(batch, duration);
          first = batch.end;
          if (first < jobs.length && state === 'active') {
            await new Promise<void>((resolve) => {
              resumeLayered = resolve;
              scheduleNextTile(() => {
                resumeLayered = undefined;
                resolve();
              });
            });
          }
        }
        if (state !== 'active') return;
        if (profile) imageProfile = this._lastImageProfile = await profile.read();
        if (state !== 'active') return;
        const times = tileTimesMs.toSorted((a, b) => a - b);
        const middle = Math.floor(times.length / 2);
        stats = this._lastExecution = {
          width, height, tiling: 'strips', tileCount: stripeCount, tileColumns: 1, tileRows: stripeCount, tileOverlap: 0,
          inputPixelCount: layered.plan.inputPixelCount, inputShapeCount: 1,
          durationMs: now() - executionStartTime,
          tileTimeMs: {
            min: times[0], median: times.length % 2 ? times[middle] : (times[middle - 1] + times[middle]) / 2,
            mean: times.reduce((sum, value) => sum + value, 0) / times.length, max: times.at(-1)!
          }
        };
        unregisterDeviceLoss();
      } finally {
        profile?.dispose();
        this._layeredInUse = false;
      }
      await done(output as DenoiseOutput<T>, stats!, imageProfile);
      if (state === 'active') state = 'settled';
    };

    const prepare = async <Result>(pending: Promise<Result>) => {
      this._automaticTilePreparation = pending;
      try {
        return await pending;
      } finally {
        if (this._automaticTilePreparation === pending) this._automaticTilePreparation = undefined;
      }
    };

    const startExecution = async () => {
      while (state === 'active' && this._automaticTilePreparation) {
        await this._automaticTilePreparation.catch(() => undefined);
      }
      if (state !== 'active') return;
      const executor = this._nativeExecutor;
      if (defaultPlanner && executor) {
        const { minTileSize, targetTileTimeMs } = tileController;
        const limits = this._device.limits;
        const route = this._layeredRoutes.get(imageSize);
        const layeredKernels = executor.subgroupsAvailable || this._modelSpec === OIDN_UNET_LARGE_SPEC;
        let layered = this._layeredInUse || route === 'tiles' ? undefined : executor.currentLayered?.(width, height);
        // Strips cost little more than one whole tile, while several tiles
        // recompute their overlap. Choose them from the geometry alone so the
        // first frame of an image size already uses them.
        if (!layered && !this._layeredInUse && !profileImage && layeredKernels && route !== 'tiles' &&
            fallbackPlan.tiles.length > 1) {
          layered = await prepare(this._activateLayeredNow(executor, width, height, hdr, () => state === 'active'));
          if (state !== 'active') return;
          this._layeredRoutes.set(imageSize, layered ? 'strips' : 'tiles');
        }
        if (layered) {
          await runLayered(layered);
          return;
        }
        const retired = this._layeredInUse ? undefined : executor.retireLayered?.();
        if (retired) await prepare(retired);
        if (state !== 'active') return;
        const selectCandidate = () => {
          const weightBytes = executor.weightBuffers.reduce((total, buffer) => total + buffer.size, 0);
          return defaultPlanner.select(fallbackPlan, minTileSize, targetTileTimeMs, limits, weightBytes,
            (w, h) => executor.tileFootprint(w, h));
        };
        let candidate = selectCandidate();
        while (candidate) {
          const shapes = tileInputShapes(candidate);
          const preparation = executor.prepareLargerTileShapes(shapes, () => state === 'active');
          if (!preparation || await prepare(preparation)) {
            plan = candidate;
            break;
          }
          if (state !== 'active') return;
          defaultPlanner.rejectAllocation(candidate);
          candidate = selectCandidate();
        }
      } else {
        const retired = this._layeredInUse ? undefined : executor?.retireLayered?.();
        if (retired) await prepare(retired);
      }
      await executeTile(0);
    };

    unregisterDeviceLoss = this._registerExecutionFailure(settleError);
    void startExecution().catch(settleError);

    return () => {
      if (state !== 'active') return;
      state = 'aborted';
      cancelScheduledTile();
      unregisterDeviceLoss();
    };
  }

  dispose() {
    this._layeredRoutes.clear();
    this._dataProcessGPU?.dispose();
    this._nativeExecutor?.dispose();
    this._webNNExecutor?.dispose();
  }
}

export default Denoiser;
export { Denoiser };
