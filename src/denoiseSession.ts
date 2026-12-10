import { DefaultGPUTilePlanner } from './defaultGPUTilePlanner.js';
import { TilingPolicy, type DenoiserConfig } from './denoiserConfig.js';
import type { LayeredExecution } from './layeredExecution.js';
import { OIDN_UNET_LARGE_SPEC, type UNetModelSpec } from './modelSpec.js';
import type { NativeUNetExecutionProfile, NativeUNetExecutor, PreparedLayered } from './nativeUNet.js';
import type { GPUDataProcess, HDRTransfer } from './process.js';
import { OIDN_TILE_ALIGNMENT } from './tileScheduler.js';
import { TileProcessor, type TileExecutor } from './tileProcessor.js';
import type { DenoiseStats, Tiling } from './UNet.js';
import type { WebNNUNetExecutor } from './webnnUNet.js';
import { WORKGROUP_SIZE } from './WGPUComputePass.js';

function roundUp(a: number, b: number) {
  return Math.ceil(a / b) * b;
}

/** Executors of one denoiser; the library's tests substitute them. */
export interface DenoiserBackend {
  native?: NativeUNetExecutor;
  webnn?: WebNNUNetExecutor;
  /** Replaces per-tile conversion and execution. */
  executeTile?: TileExecutor;
  /** Creates the adaptive GPU tile planner of an image size. */
  createTilePlanner?: (width: number, height: number) => DefaultGPUTilePlanner;
}

/** Fails every active run once when the device is lost. */
export class DeviceLossMonitor {
  private readonly _active = new Set<(reason: unknown) => void>();
  private _settled = false;
  private _reason: unknown;

  constructor(device: GPUDevice) {
    const lost = (device as GPUDevice & { lost?: Promise<GPUDeviceLostInfo> }).lost;
    if (!lost) return;
    const failAll = (reason: unknown) => {
      if (this._settled) return;
      this._settled = true;
      this._reason = reason;
      const active = [...this._active];
      this._active.clear();
      for (const fail of active) fail(reason);
    };
    void lost.then(
      (info) => failAll(new Error(`WebGPU device lost: ${info.message}`)),
      failAll
    );
  }

  get lost() {
    return this._settled;
  }

  get activeCount() {
    return this._active.size;
  }

  /** Registers a run; returns its deregistration. */
  register(fail: (reason: unknown) => void) {
    this._active.add(fail);
    if (this._settled) {
      this._active.delete(fail);
      queueMicrotask(() => fail(this._reason));
    }
    return () => this._active.delete(fail);
  }
}

/** State a denoiser keeps across runs: executors, tiling, routes, results. */
export class DenoiseSession {
  readonly aux: boolean;
  readonly hdr: boolean;
  readonly hdrTransfer: HDRTransfer;
  readonly tiling: TilingPolicy;
  readonly tiles: TileProcessor;
  readonly native?: NativeUNetExecutor;
  readonly webnn?: WebNNUNetExecutor;
  readonly executeTile: TileExecutor;
  readonly createTilePlanner: (width: number, height: number) => DefaultGPUTilePlanner;

  /** Route chosen by the first automatic run of an image size. */
  readonly layeredRoutes = new Map<string, 'tiles' | 'strips'>();
  /** Strips prepared by prepareForImage, activated by the next run of that size. */
  private _staged?: { size: string; prepared: PreparedLayered };
  /**
   * Strip preparations run one at a time: each allocation's budget check
   * counts the resident and staged workspaces, not other allocations in flight.
   */
  private _layeredQueue: Promise<unknown> = Promise.resolve();
  private _layeredPending = 0;
  defaultGPUTilePlanner?: DefaultGPUTilePlanner;
  defaultGPUWorkspace?: { size: string; version: number; conversion?: GPUDataProcess };
  /** Workspace preparation that later runs wait for. */
  automaticTilePreparation?: Promise<unknown>;
  layeredInUse = false;

  lastExecution?: DenoiseStats;
  profileNextImage = false;
  lastImageProfile?: NativeUNetExecutionProfile;

  constructor(
    readonly device: GPUDevice,
    readonly modelSpec: UNetModelSpec,
    readonly inputChannels: number,
    aux: boolean,
    config: DenoiserConfig,
    backend: DenoiserBackend,
    autoRoutingKernels: boolean | undefined,
    readonly deviceLoss: DeviceLossMonitor
  ) {
    this.aux = aux;
    this.hdr = config.hdr;
    this.hdrTransfer = config.hdrTransfer;
    this.native = backend.native;
    this.webnn = backend.webnn;
    this.tiling = new TilingPolicy(config, autoRoutingKernels);
    this.tiles = new TileProcessor(device, aux, config.hdrTransfer, backend.native, backend.webnn);
    this.executeTile = backend.executeTile ?? this.tiles.executeTile;
    this.createTilePlanner = backend.createTilePlanner ?? ((width, height) => new DefaultGPUTilePlanner(width, height));
  }

  /** Half of the receptive field, rounded up to the tile alignment. */
  get defaultTileOverlap() {
    return roundUp(this.modelSpec.receptiveField / 2, OIDN_TILE_ALIGNMENT);
  }

  resolveTileOverlap(tileOverlap: number | undefined) {
    return tileOverlap === undefined
      ? this.defaultTileOverlap
      : roundUp(Math.max(0, tileOverlap), OIDN_TILE_ALIGNMENT);
  }

  resolveTiling(width: number, height: number, tiling?: Tiling, wholeImage?: boolean) {
    return this.tiling.resolve(tiling, wholeImage, () => this.wholeImageFits(width, height));
  }

  /** Checks one whole-image tile against the device's buffer and dispatch limits. */
  wholeImageFits(width: number, height: number) {
    const executor = this.native;
    if (!executor) return true;
    const limits = this.device.limits;
    const bufferLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    const dispatchLimit = limits.maxComputeWorkgroupsPerDimension;
    if (width * height * 16 > bufferLimit) return false;
    const alignedWidth = roundUp(width, OIDN_TILE_ALIGNMENT);
    const alignedHeight = roundUp(height, OIDN_TILE_ALIGNMENT);
    if (Math.ceil(Math.max(alignedWidth, alignedHeight) / WORKGROUP_SIZE) > dispatchLimit) return false;
    const footprint = executor.tileFootprint(alignedWidth, alignedHeight);
    // A footprint that cannot be estimated does not fit.
    return footprint !== undefined &&
      footprint.largestStorageBuffer <= bufferLimit && footprint.maxWorkgroups <= dispatchLimit;
  }

  /** Row strips need subgroups, except for Large. */
  layeredKernels(executor: NativeUNetExecutor) {
    return executor.subgroupsAvailable || this.modelSpec === OIDN_UNET_LARGE_SPEC;
  }

  isWarmGPUTileWorkspace(size: string, version: number) {
    const workspace = this.defaultGPUWorkspace;
    return workspace?.size === size && workspace.version === version && workspace.conversion === this.tiles.conversion;
  }

  /**
   * Prepares strips for a size without touching the resident workspace,
   * whose output a running or returned execution may still use. The next
   * run of that size activates the staged preparation.
   */
  stageLayered(executor: NativeUNetExecutor, width: number, height: number, hdr: boolean) {
    return this._serializeLayered(() => this._stageLayered(executor, width, height, hdr));
  }

  private async _stageLayered(executor: NativeUNetExecutor, width: number, height: number, hdr: boolean) {
    const size = `${width}x${height}`;
    if (this._staged?.size === size) return true;
    this._discardStaged();
    const isCurrent = () => !this.deviceLoss.lost;
    const prepared = await this._prepareLayered(executor, width, height, hdr, isCurrent);
    if (!prepared) return false;
    this._discardStaged();
    this._staged = { size, prepared };
    return true;
  }

  /** Activates strips for a run, which takes ownership of the strip and tile outputs. */
  activateLayeredNow(
    executor: NativeUNetExecutor,
    width: number,
    height: number,
    hdr: boolean,
    isActive: () => boolean
  ): Promise<LayeredExecution | undefined> {
    return this._serializeLayered(() => this._activateLayered(executor, width, height, hdr, isActive));
  }

  private _serializeLayered<R>(work: () => Promise<R>): Promise<R> {
    this._layeredPending++;
    const result = this._layeredQueue.then(work, work).finally(() => { this._layeredPending--; });
    this._layeredQueue = result.catch(() => undefined);
    return result;
  }

  private async _activateLayered(
    executor: NativeUNetExecutor,
    width: number,
    height: number,
    hdr: boolean,
    isActive: () => boolean
  ): Promise<LayeredExecution | undefined> {
    const isCurrent = () => isActive() && !this.deviceLoss.lost;
    const staged = this._staged;
    let prepared: PreparedLayered | undefined;
    if (staged?.size === `${width}x${height}`) {
      this._staged = undefined;
      prepared = staged.prepared;
    } else {
      this._discardStaged();
      prepared = await this._prepareLayered(executor, width, height, hdr, isCurrent);
    }
    if (!prepared) return undefined;
    if (!isCurrent()) {
      prepared.workspace?.dispose();
      return undefined;
    }
    this.defaultGPUWorkspace = undefined;
    return executor.activateLayered(prepared, isCurrent, () => this.tiles.releaseConversion());
  }

  private async _prepareLayered(
    executor: NativeUNetExecutor,
    width: number,
    height: number,
    hdr: boolean,
    isCurrent: () => boolean
  ): Promise<PreparedLayered | undefined> {
    let prepared: PreparedLayered | undefined;
    try {
      prepared = await executor.prepareLayered(width, height, hdr, this.hdrTransfer, isCurrent, [],
        () => this.tiles.conversion?.bufferBytes() ?? 0);
    } catch {
      return undefined;
    }
    if (prepared && !isCurrent()) {
      prepared.workspace?.dispose();
      return undefined;
    }
    return prepared;
  }

  /** The staged strip preparation's size, if any. */
  get stagedLayeredSize() {
    return this._staged?.size;
  }

  private _discardStaged() {
    const staged = this._staged;
    this._staged = undefined;
    staged?.prepared.workspace?.dispose();
  }

  /**
   * Releases the buffers of staged strips when a run takes rectangular
   * tiles, which allocate their own workspace. The compiled bands stay
   * staged and allocate when a run of their size activates them. Queued
   * behind any strip preparation in flight, so a workspace that is still
   * being staged is released before the tiles allocate.
   */
  releaseStagedBuffers(): Promise<void> | undefined {
    if (!this._layeredPending && !this._staged?.prepared.workspace) return undefined;
    return this._serializeLayered(async () => {
      const staged = this._staged;
      if (!staged?.prepared.workspace) return;
      staged.prepared.workspace.dispose();
      this._staged = { size: staged.size, prepared: { bands: staged.prepared.bands } };
    });
  }

  canProfile() {
    return !!this.native && !!this.device.features?.has('timestamp-query');
  }

  dispose() {
    this._discardStaged();
    this.layeredRoutes.clear();
    this.tiles.dispose();
    this.native?.dispose();
    this.webnn?.dispose();
  }
}
