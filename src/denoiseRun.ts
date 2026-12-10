import type { DefaultGPUTilePlanner } from './defaultGPUTilePlanner.js';
import { tileInputShapes } from './defaultGPUTilePlanner.js';
import type { ResolvedRoute } from './denoiserConfig.js';
import type { DenoiseSession } from './denoiseSession.js';
import type { LayeredExecution } from './layeredExecution.js';
import type { NativeUNetExecutionProfile } from './nativeUNet.js';
import { warnDeprecated } from './deprecation.js';
import { avgLogLum } from './process.js';
import { OIDN_TILE_ALIGNMENT, planTileGrid, type TilePlan } from './tileScheduler.js';
import type { GPUTileInputs } from './tileProcessor.js';
import type {
  DenoiseExecutionInfo,
  DenoiseImage,
  DenoiseInputs,
  DenoiseOutput,
  DenoiseProgress,
  DenoiseProgressCallback,
  DenoiseRoute,
  DenoiseStats,
  DeprecatedDenoiseStats,
  GPUImageData,
  HDRImageData,
  Priority,
  Scheduling,
  SubmitTimes
} from './UNet.js';

/** Upper bound on waiting for a display frame between tiles. */
const ANIMATION_FRAME_FALLBACK_MS = 100;

/** Inputs and normalized options of one run. */
export interface RunParams<T extends DenoiseImage> extends DenoiseInputs<T> {
  priority: Priority;
  /** HDR color scale; undefined selects the automatic scale. */
  inputScale?: number;
  denoiseAlpha?: boolean;
  scheduling?: Scheduling;
  progress?: DenoiseProgressCallback<T>;
  error?: (reason: unknown) => void | Promise<void>;
}

export type RunComplete<T extends DenoiseImage> = (
  output: DenoiseOutput<T>,
  stats: DenoiseStats & DeprecatedDenoiseStats,
  profile: NativeUNetExecutionProfile | undefined
) => void | Promise<void>;

type RunState = 'active' | 'aborted' | 'settled';

/** The stats of a call; the 0.7.0 fields stay readable but are not enumerable. */
function callStats(info: DenoiseExecutionInfo): DenoiseStats & DeprecatedDenoiseStats {
  const { route, parts, durationMs, submitMs } = info;
  const stats = { route, parts, durationMs, submitMs };
  const legacy: DeprecatedDenoiseStats = {
    tiling: route === 'whole' ? 'none' : route, tileCount: parts, tileTimeMs: submitMs,
    width: info.width, height: info.height, tileColumns: info.tileColumns, tileRows: info.tileRows,
    tileOverlap: info.tileOverlap, inputPixelCount: info.inputPixelCount, inputShapeCount: info.inputShapeCount
  };
  for (const [key, value] of Object.entries(legacy)) {
    Object.defineProperty(stats, key, {
      get: () => {
        warnDeprecated('legacyStats');
        return value;
      }
    });
  }
  return stats as DenoiseStats & DeprecatedDenoiseStats;
}

function roundUp(a: number, b: number) {
  return Math.ceil(a / b) * b;
}

export function isGPUImageData(
  data: ImageData | GPUImageData | HDRImageData
): data is GPUImageData {
  return data.data instanceof GPUBuffer || data.data instanceof GPUTexture;
}

const now = () =>
  typeof performance === 'undefined' ? Date.now() : performance.now();

function summarizeTimes(times: readonly number[]): SubmitTimes {
  const sorted = [...times].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return {
    min: sorted[0],
    median: sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2,
    mean: sorted.reduce((sum, value) => sum + value, 0) / sorted.length,
    max: sorted[sorted.length - 1]
  };
}

/**
 * One denoise run: input preparation, route selection (one tile,
 * rectangular tiles or row strips), scheduling, profiling and settlement.
 * Exactly one of `done` and the error callback is called, unless the run
 * is aborted first.
 */
export class DenoiseRun<T extends DenoiseImage> {
  private _state: RunState = 'active';
  private _scheduledTimer?: ReturnType<typeof setTimeout>;
  private _scheduledAnimationFrame?: number;
  private _resumeLayered?: () => void;
  private _unregisterDeviceLoss: () => boolean = () => false;
  /** Pending error scopes of this run's submissions. */
  private readonly _gpuErrors: Promise<GPUError | null>[] = [];
  /** Lets a queued CPU execution scope its deferred submission to this run. */
  private readonly _cpuControl = {
    isActive: () => this._active,
    scoped: <R>(submit: () => R) => this._scoped(submit)
  };

  private readonly _width: number;
  private readonly _height: number;
  private readonly _imageSize: string;
  private readonly _route: ResolvedRoute;
  private readonly _fallbackPlan: TilePlan;
  private _plan: TilePlan;
  private _defaultPlanner?: DefaultGPUTilePlanner;
  private readonly _hdr: boolean;
  private readonly _rawData?: Float32Array;
  private readonly _inputScale: number = 1;
  private readonly _outputImageData?: ImageData | HDRImageData;
  private readonly _scheduling: Scheduling;

  private readonly _executionStartTime: number;
  private readonly _tileTimesMs: number[] = [];
  private readonly _profileImage: boolean;
  private readonly _layerTimes = new Map<string, number>();
  private _imageProfile?: NativeUNetExecutionProfile;

  constructor(
    private readonly _session: DenoiseSession,
    private readonly _params: RunParams<T>,
    profileRequested: boolean,
    private readonly _done: RunComplete<T>
  ) {
    const session = _session;
    const { color, albedo, normal } = _params;
    this._scheduling = _params.scheduling ?? 'event-loop';
    if (session.aux && (!albedo || !normal)) {
      throw new Error('Normal map and albedo map are both required');
    }

    if (!session.aux) {
      if (albedo || normal) {
        throw new Error('Normal map and albedo map are not required');
      }
    }

    const width = this._width = color.width;
    const height = this._height = color.height;
    this._imageSize = `${width}x${height}`;
    const route = this._route = session.resolveRoute(width, height, _params.priority);
    // The planner aligns the maximum down, so round up to keep one tile.
    const requestedTileSize = route.whole
      ? roundUp(Math.max(width, height), OIDN_TILE_ALIGNMENT)
      : route.controller.tileSize;
    this._fallbackPlan = planTileGrid(width, height, requestedTileSize, session.defaultTileOverlap);
    this._plan = this._fallbackPlan;
    let defaultPlanner: DefaultGPUTilePlanner | undefined;
    if (route.automatic && !route.whole) {
      const limits = session.device.limits;
      const bufferLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
      if ([color, albedo, normal].every((image) =>
        image === undefined || (image.data instanceof GPUBuffer && image.data.size <= bufferLimit)
      )) {
        const previous = session.defaultGPUTilePlanner;
        defaultPlanner = previous?.width === width && previous.height === height
          ? previous : session.createTilePlanner(width, height);
      }
    }
    this._defaultPlanner = defaultPlanner;
    session.defaultGPUTilePlanner = defaultPlanner;

    const hdr = this._hdr = session.hdr;
    if (!isGPUImageData(color)) {
      const rawData = this._rawData = session.tiles.processImageData(
        color,
        albedo as ImageData | HDRImageData | undefined,
        normal as ImageData | HDRImageData | undefined,
        hdr
      );
      if (hdr) {
        const channels = session.aux ? 9 : 3;
        this._inputScale = _params.inputScale ??
          avgLogLum({ data: rawData.subarray(0, width * height * channels), channels });
      }
    } else if (hdr && _params.inputScale !== undefined) {
      this._inputScale = _params.inputScale;
    }
    this._outputImageData = isGPUImageData(color)
      ? undefined
      : this._makeImageData(width, height);

    this._executionStartTime = now();
    this._profileImage = session.profileNextImage === true || (profileRequested && session.canProfile());
    session.profileNextImage = false;
  }

  /** Starts the run and returns `abort`. */
  start(): () => void {
    this._unregisterDeviceLoss = this._session.deviceLoss.register(this._settleError);
    void this._startExecution().catch(this._settleError);
    return this.abort;
  }

  /**
   * Stops the run without calling any further callback. Callable before
   * `start`, so a listener can be attached before user callbacks run.
   */
  readonly abort = () => {
    if (this._state !== 'active') return;
    this._state = 'aborted';
    this._cancelScheduledTile();
    this._unregisterDeviceLoss();
  };

  private get _active() {
    return this._state === 'active';
  }

  private _makeImageData(width: number, height: number): ImageData | HDRImageData {
    return this._hdr
      ? {
          data: new Float32Array(width * height * 4),
          width,
          height
        }
      : new ImageData(width, height);
  }

  // Scheduling

  private _cancelScheduledTile() {
    if (this._scheduledTimer !== undefined) {
      clearTimeout(this._scheduledTimer);
      this._scheduledTimer = undefined;
    }
    if (
      this._scheduledAnimationFrame !== undefined &&
      typeof cancelAnimationFrame !== 'undefined'
    ) {
      cancelAnimationFrame(this._scheduledAnimationFrame);
      this._scheduledAnimationFrame = undefined;
    }
    this._resumeLayered?.();
    this._resumeLayered = undefined;
  }

  private _scheduleNextTile(callback: () => void) {
    if (
      this._scheduling === 'event-loop' ||
      typeof requestAnimationFrame === 'undefined'
    ) {
      this._scheduledTimer = setTimeout(() => {
        this._scheduledTimer = undefined;
        callback();
      }, 0);
    } else {
      // Hidden documents pause requestAnimationFrame. Race it against a
      // timer so animation-frame scheduling still completes in background
      // tabs, minimized windows, and offscreen iframes.
      const run = () => {
        this._cancelScheduledTile();
        callback();
      };
      this._scheduledAnimationFrame = requestAnimationFrame(run);
      this._scheduledTimer = setTimeout(run, ANIMATION_FRAME_FALLBACK_MS);
    }
  }

  // Settlement

  private readonly _settleError = (reason: unknown) => {
    if (this._state !== 'active') return;
    this._state = 'settled';
    this._cancelScheduledTile();
    this._unregisterDeviceLoss();
    const { error } = this._params;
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

  /**
   * Runs one synchronous submission inside validation and out-of-memory
   * error scopes. Scopes open and close without an intervening await, so
   * concurrent work on the device cannot pop them.
   */
  private _scoped<R>(submit: () => R): R {
    const device = this._session.device;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    try {
      return submit();
    } finally {
      const validation = device.popErrorScope();
      const memory = device.popErrorScope();
      this._gpuErrors.push(validation.catch(() => null), memory.catch(() => null));
    }
  }

  /**
   * Reads the error scopes of the submissions so far and rejects the run
   * on the first GPU error. Returns whether the run can go on. Stats,
   * profiles and adaptive state change only after this succeeds.
   */
  private async _submissionsSucceeded() {
    const errors = await Promise.all(this._gpuErrors.splice(0));
    if (!this._active) return false;
    const gpuError = errors.find((error) => error !== null);
    if (gpuError) this._settleError(gpuError);
    return !gpuError;
  }

  /** Records the execution details and settles with the stats. */
  private async _complete(output: DenoiseOutput<T>, info: DenoiseExecutionInfo) {
    this._session.lastExecution = info;
    await this._done(output, callStats(info), this._imageProfile);
    if (this._state === 'active') this._state = 'settled';
  }

  // Route selection

  private async _prepare<Result>(pending: Promise<Result>) {
    const session = this._session;
    session.automaticTilePreparation = pending;
    try {
      return await pending;
    } finally {
      if (session.automaticTilePreparation === pending) session.automaticTilePreparation = undefined;
    }
  }

  /**
   * Selects the route and runs it. Strips cost little more than one whole
   * tile, while several tiles recompute their overlap, so strips are chosen
   * from the geometry alone and the first frame of an image size already
   * uses them. Otherwise the plan expands to the largest candidate whose
   * workspace allocates. Warm routes submit their first work synchronously.
   */
  private async _startExecution() {
    const session = this._session;
    while (this._active && session.automaticTilePreparation) {
      await session.automaticTilePreparation.catch(() => undefined);
    }
    if (!this._active) return;
    const executor = session.native;
    const defaultPlanner = this._defaultPlanner;
    if (defaultPlanner && executor) {
      const { minTileSize, targetTileTimeMs } = this._route.controller;
      const limits = session.device.limits;
      const route = session.layeredRoutes.get(this._imageSize);
      let layered = session.layeredInUse || route === 'tiles'
        ? undefined
        : executor.currentLayered?.(this._width, this._height);
      if (!layered && !session.layeredInUse && !this._profileImage && session.layeredKernels(executor) &&
          route !== 'tiles' && this._fallbackPlan.tiles.length > 1) {
        layered = await this._prepare(session.activateLayeredNow(
          executor, this._width, this._height, this._hdr, () => this._active));
        if (!this._active) return;
        session.layeredRoutes.set(this._imageSize, layered ? 'strips' : 'tiles');
      }
      if (layered) {
        await this._runLayered(layered);
        return;
      }
      const releasing = session.releaseStagedBuffers();
      if (releasing) await this._prepare(releasing);
      if (!this._active) return;
      const retired = session.layeredInUse ? undefined : executor.retireLayered?.();
      if (retired) await this._prepare(retired);
      if (!this._active) return;
      // An alpha run keeps the fallback tiles.
      if (this._params.denoiseAlpha) {
        this._defaultPlanner = session.defaultGPUTilePlanner = undefined;
        await this._executeTile(0);
        return;
      }
      const selectCandidate = () => {
        const weightBytes = executor.weightBuffers.reduce((total, buffer) => total + buffer.size, 0);
        return defaultPlanner.select(this._fallbackPlan, minTileSize, targetTileTimeMs, limits, weightBytes,
          (w, h) => executor.tileFootprint(w, h));
      };
      let candidate = selectCandidate();
      while (candidate) {
        const shapes = tileInputShapes(candidate);
        const preparation = executor.prepareLargerTileShapes(shapes, () => this._active);
        if (!preparation || await this._prepare(preparation)) {
          this._plan = candidate;
          break;
        }
        if (!this._active) return;
        defaultPlanner.rejectAllocation(candidate);
        candidate = selectCandidate();
      }
    } else {
      const releasing = session.releaseStagedBuffers();
      if (releasing) await this._prepare(releasing);
      if (!this._active) return;
      const retired = session.layeredInUse ? undefined : executor?.retireLayered?.();
      if (retired) await this._prepare(retired);
    }
    await this._executeTile(0);
  }

  // Rectangular tiles

  private async _executeTile(tileIndex: number): Promise<void> {
    if (!this._active) {
      return;
    }
    const session = this._session;
    const plan = this._plan;
    const { color, albedo, normal, progress } = this._params;
    const width = this._width;
    const height = this._height;
    const tile = plan.tiles[tileIndex];
    const outputTileData = isGPUImageData(color)
      ? undefined
      : this._makeImageData(tile.output.width, tile.output.height);
    const tileStartTime = now();
    if (this._profileImage) session.native!.profileNextExecution();
    const inputs: Float32Array | GPUTileInputs = isGPUImageData(color)
      ? {
          color: color.data,
          albedo: (albedo as GPUImageData | undefined)?.data,
          normal: (normal as GPUImageData | undefined)?.data
        }
      : this._rawData!;
    const resGPUBuffer = await this._scoped(() => session.executeTile(
      inputs,
      outputTileData,
      this._outputImageData,
      tile,
      tileIndex === 0 && plan.tiles.length > 1,
      width,
      height,
      this._hdr,
      this._params.denoiseAlpha,
      this._inputScale,
      this._cpuControl
    ));
    if (!this._active) return;
    // Fence this tile before progress can submit work that consumes its
    // output. That work can stay queued while denoising completes.
    const gpuDone = session.device.queue.onSubmittedWorkDone().then(now);
    void gpuDone.catch(() => undefined);
    if (this._profileImage) {
      const profile = await session.native!.getLastExecutionProfile();
      for (const layer of profile?.layers ?? []) {
        this._layerTimes.set(layer.id, (this._layerTimes.get(layer.id) ?? 0) + layer.durationMs);
      }
    }
    if (!this._active) return;
    const output = this._outputImageData || {
      data: resGPUBuffer,
      width,
      height
    };
    if (progress) {
      await progress({
        output: output as DenoiseOutput<T>,
        region: { ...tile.output },
        // Undefined for GPU input.
        data: outputTileData as DenoiseProgress<T>['data'],
        index: tileIndex,
        count: plan.tiles.length
      });
    }
    if (!this._active) return;

    const hasNextTile = tileIndex + 1 < plan.tiles.length;
    const gpuDoneTime = await gpuDone;
    this._tileTimesMs.push(gpuDoneTime - tileStartTime);
    if (!this._active) return;

    if (hasNextTile) {
      this._scheduleNextTile(() => {
        if (!this._active) return;
        void this._executeTile(tileIndex + 1).catch(this._settleError);
      });
    } else {
      await this._finishTiles(output as DenoiseOutput<T>);
    }
  }

  private async _finishTiles(output: DenoiseOutput<T>) {
    if (!await this._submissionsSucceeded()) return;
    const session = this._session;
    const plan = this._plan;
    const tileTimesMs = this._tileTimesMs;
    const info = this._executionInfo(plan.tiles.length === 1 ? 'whole' : 'tiles', plan);
    // Adapt only from complete executions. Cancelled work is commonly
    // contending with interactive rendering and is not representative.
    let coldWorkspace = false;
    const defaultPlanner = this._defaultPlanner;
    if (defaultPlanner && defaultPlanner === session.defaultGPUTilePlanner) {
      const version = session.native!.tileWorkspaceVersion;
      const conversion = session.tiles.conversion;
      coldWorkspace = !session.isWarmGPUTileWorkspace(this._imageSize, version);
      session.defaultGPUWorkspace = { size: this._imageSize, version, conversion };
      if (coldWorkspace || !this._profileImage) defaultPlanner.observe(plan, tileTimesMs, coldWorkspace);
    } else {
      session.defaultGPUWorkspace = undefined;
    }
    const tileController = this._route.controller;
    if (!coldWorkspace && !this._profileImage && plan === this._fallbackPlan && plan.tiles.length > 1 &&
        tileController.enabled) {
      tileController.observe(tileTimesMs);
    }
    // GPU inference is complete; device loss can no longer affect this
    // execution. Deregister before the user callback resolves so a
    // completed execution never remains retained by the device watcher.
    this._unregisterDeviceLoss();
    if (this._profileImage) {
      const layers = [...this._layerTimes].map(([id, durationMs]) => ({ id, durationMs }));
      this._imageProfile = session.lastImageProfile = {
        totalMs: layers.reduce((sum, layer) => sum + layer.durationMs, 0), layers
      };
    }
    await this._complete(output, info);
  }

  private _executionInfo(
    route: DenoiseRoute,
    grid: Pick<TilePlan, 'columns' | 'rows' | 'overlap' | 'inputPixelCount' | 'inputShapeCount'>
  ): DenoiseExecutionInfo {
    const parts = grid.columns * grid.rows;
    const submitMs = summarizeTimes(this._tileTimesMs);
    return {
      route, parts, durationMs: now() - this._executionStartTime, submitMs,
      width: this._width, height: this._height,
      tileColumns: grid.columns, tileRows: grid.rows, tileOverlap: grid.overlap,
      inputPixelCount: grid.inputPixelCount, inputShapeCount: grid.inputShapeCount,
      tileCount: parts, tileTimeMs: submitMs
    };
  }

  // Row strips

  private async _runLayered(layered: LayeredExecution) {
    const session = this._session;
    const { color, albedo, normal, progress } = this._params;
    const width = this._width;
    const height = this._height;
    const inputBuffers = [color.data, albedo?.data, normal?.data].filter(
      (buffer): buffer is GPUBuffer => buffer instanceof GPUBuffer
    );
    session.layeredInUse = true;
    const output = { data: layered.output, width, height } as DenoiseOutput<T>;
    let profile: ReturnType<LayeredExecution['createProfile']> | undefined;
    let info: DenoiseExecutionInfo;
    try {
      layered.setInputScale(this._hdr ? this._inputScale : 1);
      if (this._profileImage) profile = layered.createProfile();
      const jobs = layered.plan.jobs;
      const stripeCount = jobs.filter(({ kind }) => kind === 'output').length;
      let stripe = 0;
      for (let first = 0; first < jobs.length;) {
        if (!this._active) return;
        const batch = layered.nextBatch(first, this._route.controller.targetTileTimeMs);
        const start = now();
        this._scoped(() => layered.submit(
          inputBuffers, first, batch.end, first === 0 && !!progress, !!this._params.denoiseAlpha, profile));
        const gpuDone = session.device.queue.onSubmittedWorkDone().then(now);
        void gpuDone.catch(() => undefined);
        if (progress) for (const job of jobs.slice(first, batch.end)) {
          if (!this._active) return;
          if (job.kind !== 'output') continue;
          const { start, end } = job.rows;
          const { outputX, outputWidth } = layered.plan.columns[job.column];
          await progress({
            output, region: { x: outputX, y: start, width: outputWidth, height: end - start },
            data: undefined as DenoiseProgress<T>['data'],
            index: stripe++, count: stripeCount
          });
        }
        const duration = await gpuDone - start;
        if (!await this._submissionsSucceeded()) return;
        this._tileTimesMs.push(duration);
        if (!this._profileImage && this._active) layered.observeBatch(batch, duration);
        first = batch.end;
        if (first < jobs.length && this._active) {
          await new Promise<void>((resolve) => {
            this._resumeLayered = resolve;
            this._scheduleNextTile(() => {
              this._resumeLayered = undefined;
              resolve();
            });
          });
        }
      }
      if (!this._active) return;
      if (profile) this._imageProfile = session.lastImageProfile = await profile.read();
      if (!this._active) return;
      const columns = layered.plan.columns.length;
      info = this._executionInfo('strips', {
        columns, rows: stripeCount / columns, overlap: layered.plan.overlap,
        inputPixelCount: layered.plan.inputPixelCount, inputShapeCount: 1
      });
      this._unregisterDeviceLoss();
    } finally {
      profile?.dispose();
      session.layeredInUse = false;
    }
    await this._complete(output, info!);
  }
}

function reportCallbackFailure(reason: unknown) {
  // An error callback is the terminal observer and cannot report its own
  // failure through the same channel. Keep that failure handled.
  console.error('OIDN error callback failed', reason);
}
