import { optimizeModelGraph, planModelExecution } from './graphOptimizer.js';
import { LayeredExecution } from './layeredExecution.js';
import {
  LAYERED_BANDS, LAYERED_BUDGET, LAYERED_MAX_COLUMNS, LAYERED_MIN_PREFERRED_BAND, LAYERED_PARAM_ALLOWANCE,
  layeredMinimumArena, planLayeredImage,
  splitLayeredDispatches, type LayeredPlan
} from './layeredPlan.js';
import { planColumnWindows, tileOverlap } from './tileScheduler.js';
import type { HDRTransfer } from './hdrTransfer.js';
import {
  BufferUsage,
  MapMode,
  type OIDNGPUAsyncDevice,
  type OIDNGPUBuffer,
  type OIDNGPUCommandEncoder,
  type OIDNGPUComputePipeline,
  type OIDNGPUDevice,
  type OIDNGPUMappableBuffer,
  type OIDNGPUQuerySet
} from './gpuTypes.js';
import type { ValidatedUNetModel } from './modelSpec.js';
import {
  createInputPackShader,
  NativeUNetCore,
  resolveNativeUNetPrecision as resolveCorePrecision,
  selectSubgroupMatrixConfig as selectCoreSubgroupMatrixConfig,
  type CachedExecution,
  type NativeSubgroupMatrixConfig,
  type NativeUNetExecutionProfile,
  type NativeUNetKernel,
  type NativeUNetOptions,
  type NativeUNetPrecision,
  type NativeUNetPrecisionSetting,
  type NativePipelineSpec
} from './nativeUNetCore.js';

// The browser declarations below shadow the core's OIDNGPUDevice signatures.
export * from './nativeUNetCore.js';

// A GPUDevice provides every OIDNGPUAsyncDevice operation at runtime, but its
// branded WebGPU types (GPUBindGroup, Iterable<GPUCommandBuffer>) are not
// structurally assignable, so the browser API converts at this boundary.
function asOIDNDevice(device: GPUDevice) {
  return device as unknown as OIDNGPUAsyncDevice;
}

export function resolveNativeUNetPrecision(
  device: GPUDevice,
  requested?: NativeUNetPrecisionSetting
): NativeUNetPrecision {
  return resolveCorePrecision(asOIDNDevice(device), requested);
}

export function selectSubgroupMatrixConfig(
  device: GPUDevice,
  accumulation?: 'f32' | 'f16'
): NativeSubgroupMatrixConfig | undefined {
  return selectCoreSubgroupMatrixConfig(asOIDNDevice(device), accumulation);
}

const pendingPipelinesByDevice = new WeakMap<
  OIDNGPUDevice,
  Map<string, Promise<OIDNGPUComputePipeline>>
>();

interface CompiledLayered {
  plan: LayeredPlan;
  width: number;
  height: number;
  jobs: ReturnType<typeof LayeredExecution.describe>;
  pipelines: Map<string, GPUComputePipeline>;
}

/**
 * Compiled strip bands, preferred first. A workspace allocated ahead
 * belongs to the first band; releasing it leaves the bands to allocate at
 * activation.
 */
/** Column windows of a strip layout and the network plan of one window. */
interface LayeredWindows {
  image: ReturnType<typeof planModelExecution>;
  windows: ReturnType<typeof planColumnWindows>['windows'];
  overlap: number;
}

export type PreparedLayered = { workspace?: LayeredExecution; bands: readonly CompiledLayered[] };

/** Hooks of the denoise run that owns a CPU execution. */
export interface CPURunControl {
  /** False once the run is cancelled; a queued run then submits nothing. */
  isActive(): boolean;
  /** Runs the synchronous submission inside the run's error scopes. */
  scoped<R>(submit: () => R): R;
}

/**
 * Native, model-driven OIDN U-Net executor for browser WebGPU devices. The
 * device must also provide the asynchronous WebGPU operations.
 */
export class NativeUNetExecutor extends NativeUNetCore {
  private _lastExecutionProfile?: Promise<NativeUNetExecutionProfile>;
  private _tileKernels?: Map<string, { kernel: NativeUNetKernel; quad: boolean }>;
  private _layered?: LayeredExecution;
  private _layeredMiss?: { width: number; height: number; band?: number };
  private _tileWorkspaceVersion = 0;
  /** The latest CPU run; an aborted run can leave its readback map in flight. */
  private _cpuRun?: Promise<void>;

  constructor(
    device: GPUDevice,
    model: ValidatedUNetModel,
    options?: NativeUNetOptions
  ) {
    super(asOIDNDevice(device), model, options, true);
  }

  /** @internal Increases when a tile shape allocates its execution buffers. */
  get tileWorkspaceVersion() {
    return this._tileWorkspaceVersion;
  }

  protected override _execution(width: number, height: number) {
    const cached = this._executionCache.has(`${width}x${height}`);
    const execution = super._execution(width, height);
    if (!cached) this._tileWorkspaceVersion++;
    return execution;
  }

  // Inputs and outputs are buffers of the browser device, so they are GPUBuffers.
  override execute(
    inputBuffers: readonly GPUBuffer[],
    width: number,
    height: number
  ): GPUBuffer {
    return super.execute(inputBuffers, width, height) as unknown as GPUBuffer;
  }

  /** Appends the network and output conversion, then submits the whole tile. */
  executeTile(
    encoder: GPUCommandEncoder,
    inputBuffers: readonly GPUBuffer[] | undefined,
    width: number,
    height: number,
    encodeOutput: (buffer: GPUBuffer) => GPUBuffer
  ): GPUBuffer {
    return this._execute(
      inputBuffers ?? [],
      width,
      height,
      inputBuffers === undefined,
      encoder as unknown as OIDNGPUCommandEncoder,
      (buffer) => encodeOutput(buffer as unknown as GPUBuffer) as unknown as OIDNGPUBuffer
    ) as unknown as GPUBuffer;
  }

  private get _asyncDevice() {
    return this._device as OIDNGPUAsyncDevice;
  }

  private get _pipelinePromises() {
    let pending = pendingPipelinesByDevice.get(this._device);
    if (!pending) {
      pending = new Map();
      pendingPipelinesByDevice.set(this._device, pending);
    }
    return pending;
  }

  getLastExecutionProfile() {
    return this._lastExecutionProfile;
  }

  private _pipelineAsync(key: string, code: string) {
    const ready = this._pipelineCache.get(key);
    if (ready) return Promise.resolve(ready);
    const pending = this._pipelinePromises.get(key);
    if (pending) return pending;
    const promise = this._asyncDevice.createComputePipelineAsync({
      label: `oidn/${key}`,
      layout: 'auto',
      compute: {
        module: this._device.createShaderModule({
          label: `oidn/${key}`,
          code
        }),
        entryPoint: 'main'
      }
    }).then((pipeline: OIDNGPUComputePipeline) => {
      this._pipelineCache.set(key, pipeline);
      this._pipelinePromises.delete(key);
      return pipeline;
    }, (error: unknown) => {
      this._pipelinePromises.delete(key);
      throw error;
    });
    this._pipelinePromises.set(key, promise);
    return promise;
  }

  protected override _retireExecution(execution: CachedExecution) {
    // Commands using an evicted plan may still be submitted. Defer actual
    // destruction until all work currently on the shared queue completes.
    this._retiredExecutions.add(execution);
    void this._asyncDevice.queue.onSubmittedWorkDone()
      .catch(() => undefined)
      .then(() => {
        this._retiredExecutions.delete(execution);
        this._destroyExecution(execution);
      });
  }

  /** @internal Calculates the workspace and dispatches without GPU allocations. */
  tileFootprint(width: number, height: number) {
    const kernels = this._tileKernels;
    if (!kernels) return undefined;
    const plan = planModelExecution(this._model, width, height, this._convPoolOptions());
    const slots = this._planActivationSlots(plan);
    // The input uniform has four words. Each node uniform aligns to eight.
    let bytes = 16 + 32 * plan.plannedNodes.length;
    let largestStorageBuffer = 0;
    let maxWorkgroups = 0;
    for (const { capacity } of slots) {
      bytes += capacity;
      largestStorageBuffer = Math.max(largestStorageBuffer, capacity);
    }
    for (const { node, outputShape } of plan.plannedNodes) {
      const selected = kernels.get(node.id);
      if (!selected) return undefined;
      const { kernel, quad } = selected;
      const fragments = kernel === 'subgroup-matrix' ? this._kernels.fragmentsFor(outputShape) : 0;
      const [x, y, z] = this._nodeDispatchGroups(node, outputShape, kernel, quad, fragments);
      maxWorkgroups = Math.max(maxWorkgroups, x, y, z);
    }
    return { bytes, largestStorageBuffer, maxWorkgroups };
  }

  /** @internal Returns the resident strip workspace for the requested image. */
  currentLayered(width: number, height: number) {
    const active = this._layered;
    return active?.width === width && active.height === height ? active : undefined;
  }

  private _tileWorkspaceBytes(shapes: readonly { width: number; height: number }[]) {
    let bytes = 0;
    for (const execution of [...this._executionCache.values(), ...this._retiredExecutions]) {
      for (const slot of execution.slots) bytes += slot.buffer.size;
      for (const buffer of execution.ownedBuffers) bytes += buffer.size;
    }
    for (const { width, height } of shapes) {
      if (!this._executionCache.has(`${width}x${height}`)) bytes += this.tileFootprint(width, height)?.bytes ?? Infinity;
    }
    return bytes;
  }

  /** @internal Compiles a strip layout and stages its buffers when both paths fit. */
  prepareLayered(
    width: number,
    height: number,
    hdr: boolean,
    transfer: HDRTransfer,
    isCurrent: () => boolean,
    tileShapes: readonly { width: number; height: number }[],
    conversionBytes: () => number,
    bandOverride?: number
  ) {
    const device = this._device as unknown as GPUDevice;
    const { limits } = device;
    const miss = this._layeredMiss;
    if (miss?.width === width && miss.height === height && miss.band === bandOverride) return undefined;
    const weightBytes = this.weightBuffers.reduce((bytes, buffer) => bytes + buffer.size, 0);
    const outputBytes = Math.max(80, width * height * 16);
    const candidates = outputBytes > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)
      ? [] : this._layeredWindows(width, height, weightBytes + outputBytes);
    if (!candidates.length) {
      this._layeredMiss = { width, height, band: bandOverride };
      return undefined;
    }
    return this._compileLayered(candidates, width, height, weightBytes, hdr, transfer, isCurrent, tileShapes, conversionBytes, bandOverride);
  }

  /**
   * Column counts, fewest first, whose window can hold its saved features
   * within the strip budget. More slices recompute their seams.
   */
  private _layeredWindows(width: number, height: number, fixedBytes: number) {
    const { limits } = this._device as unknown as GPUDevice;
    const overlap = tileOverlap(this._model.spec.receptiveField);
    const candidates: LayeredWindows[] = [];
    let narrowest = Infinity;
    for (let count = 1; count <= LAYERED_MAX_COLUMNS; count++) {
      const columns = planColumnWindows(width, count, overlap);
      // Alignment can widen a window over fewer columns; a later count may still be narrower.
      if (columns.inputWidth >= narrowest) continue;
      narrowest = columns.inputWidth;
      const image = planModelExecution(
        this._model, columns.inputWidth, Math.ceil(height / 16) * 16, this._convPoolOptions()
      );
      const minimum = layeredMinimumArena(image, limits.minStorageBufferOffsetAlignment);
      if (minimum === undefined) break;
      if (minimum <= limits.maxBufferSize && minimum + fixedBytes + LAYERED_PARAM_ALLOWANCE <= LAYERED_BUDGET) {
        candidates.push({ image, windows: columns.windows, overlap: columns.overlap });
      }
    }
    return candidates;
  }

  private async _compileLayered(
    candidates: readonly LayeredWindows[],
    width: number,
    height: number,
    weightBytes: number,
    hdr: boolean,
    transfer: HDRTransfer,
    isCurrent: () => boolean,
    tileShapes: readonly { width: number; height: number }[],
    conversionBytes: () => number,
    bandOverride?: number
  ): Promise<PreparedLayered | undefined> {
    const device = this._device as unknown as GPUDevice;
    const { limits } = device;
    const stride = LayeredExecution.uniformStride(limits);
    const bands: CompiledLayered[] = [];
    const large = this._model.spec.family === 'oidn-unet-large';
    const forceMiddleRows = large && width * height >= 1920 * 1080;
    const availableBands = large && width === 1920 && height === 1080 ? LAYERED_BANDS.slice(1) : LAYERED_BANDS;
    // Columns are tried fewest first with long bands, then with short bands; a
    // count whose layouts all exceed a limit falls through to more columns.
    // Each pass contributes the bands of its first fitting count, so a failed
    // allocation can still fall back to short bands, as without columns. The
    // short pass starts at the count the long pass chose: fewer columns need
    // a larger arena than the one that just failed.
    const passes = bandOverride === undefined
      ? [availableBands.filter((band) => band >= LAYERED_MIN_PREFERRED_BAND),
          availableBands.filter((band) => band < LAYERED_MIN_PREFERRED_BAND)]
      : [[bandOverride]];
    let firstCandidate = 0;
    for (const passBands of passes) for (const [index, { image, windows, overlap }] of candidates.entries()) {
      if (index < firstCandidate) continue;
      const passStart = bands.length;
      for (const band of passBands) {
        if (!isCurrent() || this._disposed) return undefined;
        const layout = planLayeredImage(image, width, height, band, limits.minStorageBufferOffsetAlignment, windows, overlap);
        if (!layout) return undefined;
        const plan = splitLayeredDispatches(layout, forceMiddleRows);
        const peak = weightBytes + plan.arenaBytes + plan.outputBytes +
          Math.max(LAYERED_PARAM_ALLOWANCE, stride * plan.jobs.length);
        if (peak > LAYERED_BUDGET || plan.arenaBytes > limits.maxBufferSize ||
            plan.largestBinding > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) ||
            stride * plan.jobs.length > limits.maxBufferSize) continue;

        const jobs = LayeredExecution.describe(plan, width, height, hdr, transfer, (node, shape) => {
          const spec = this._nodePipelineSpec(node, node.id === image.spec.output);
          const convId = node.op === 'fusedConvReluMaxPool2d' || node.op === 'fusedUpsampleConcatConv2d'
            ? node.conv.id : node.id;
          const packed = this._packedConvs.get(convId);
          return {
            spec, dispatch: this._nodeDispatchGroups(node, shape, spec.kernel ?? 'direct', spec.quad ?? false, 0),
            weights: packed?.weights as GPUBuffer | undefined,
            bias: packed?.bias as GPUBuffer | undefined
          };
        }, (node, layout) => this._nodePipelineSpec(node, node.id === image.spec.output, undefined, layout));
        if (jobs.some(({ groups }) => groups.some((count) => count > limits.maxComputeWorkgroupsPerDimension))) continue;
        const specs = new Map(jobs.flatMap(({ pipeline, alpha }) => alpha ? [pipeline, alpha] : [pipeline])
          .map((pipeline) => [pipeline.key, pipeline]));
        const pipelines = new Map(await Promise.all([...specs.values()].map(async ({ key, code }) =>
          [key, await this._pipelineAsync(key, code) as GPUComputePipeline] as const
        )));
        if (!isCurrent() || this._disposed) return undefined;
        const compiled = { plan, width, height, jobs, pipelines };
        // The resident workspace stays allocated until activation, so it counts
        // toward the peak; otherwise allocation waits for activation to release it.
        const resident = this._layered?.bytes ?? 0;
        if (!bands.length && peak + resident + this._tileWorkspaceBytes(tileShapes) + conversionBytes() <= LAYERED_BUDGET) {
          const workspace = await this._allocateLayered(compiled);
          if (!isCurrent() || this._disposed) {
            workspace?.dispose();
            return undefined;
          }
          if (workspace) return { workspace, bands: [compiled] };
        }
        // The preferred band may fit after releasing P1. Compile the fallback
        // bands now as well so activation never has to compile a shader.
        bands.push(compiled);
      }
      if (bands.length > passStart) {
        firstCandidate = index;
        break;
      }
    }
    if (bands.length) return { bands };
    this._layeredMiss = { width, height, band: bandOverride };
    return undefined;
  }

  private async _allocateLayered({ plan, width, height, jobs, pipelines }: CompiledLayered) {
    const device = this._device as unknown as GPUDevice;
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    let output: GPUBuffer | undefined;
    let workspace: LayeredExecution | undefined;
    let failure: unknown;
    try {
      output = this._resources.track('gpu-buffer', device.createBuffer({
        label: 'oidn/rows/output', size: plan.outputBytes, usage: GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      }));
      workspace = new LayeredExecution(device, this._resources, plan, width, height, output, jobs, pipelines);
    } catch (error) {
      failure = error;
    }
    const [oom, validation] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
    if (workspace && !oom && !validation) return workspace;
    if (workspace) workspace.dispose();
    else this._releaseBuffer(output);
    if (!oom && (failure || validation)) throw failure ?? validation;
    return undefined;
  }

  /** @internal Transfers a prepared workspace to the strip path at a frame boundary. */
  async activateLayered(prepared: PreparedLayered, isActive: () => boolean, releaseTileOutput: () => void) {
    let workspace = prepared.workspace;
    try {
      await this._asyncDevice.queue.onSubmittedWorkDone();
      if (!isActive() || this._disposed) return undefined;
      this._destroyLayered();
      this._retainTileShapes([]);
      releaseTileOutput();
      if (!workspace) {
        for (const compiled of prepared.bands) {
          workspace = await this._allocateLayered(compiled);
          if (workspace || !isActive() || this._disposed) break;
        }
      }
      if (!isActive() || this._disposed) return undefined;
      this._layered = workspace;
      workspace = undefined;
      return this._layered;
    } finally {
      workspace?.dispose();
    }
  }

  /** @internal Retires the other path's workspace before allocating tiles. */
  retireLayered() {
    if (this._layered) return this._asyncDevice.queue.onSubmittedWorkDone().then(() => this._destroyLayered());
    return undefined;
  }

  private _destroyLayered() {
    this._layered?.dispose();
    this._layered = undefined;
  }

  override dispose() {
    this._destroyLayered();
    super.dispose();
  }

  /** @internal Prepares an expanded layout before any of its tiles are submitted. */
  prepareLargerTileShapes(
    shapes: readonly { width: number; height: number }[],
    isActive: () => boolean
  ) {
    if (this._retiredExecutions.size === 0 && this._executionCache.size === shapes.length &&
        shapes.every(({ width, height }) => this._executionCache.has(`${width}x${height}`))) {
      return undefined;
    }
    return this._allocateTileShapes(shapes, isActive);
  }

  private async _allocateTileShapes(
    shapes: readonly { width: number; height: number }[],
    isActive: () => boolean
  ) {
    const device = this._device as unknown as GPUDevice;
    await device.queue.onSubmittedWorkDone();
    if (!isActive()) return false;
    this._retainTileShapes(shapes);
    try {
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      let failure: unknown;
      try {
        this.prewarm(shapes);
      } catch (error) {
        failure = error;
      }
      // Pop both scopes before yielding on the host's device. Allocation can
      // also invalidate a bind group, so give the allocation error precedence.
      const [allocationError, validationError] = await Promise.all([
        device.popErrorScope(), device.popErrorScope()
      ]);
      if (allocationError) {
        this._retainTileShapes([]);
        return false;
      }
      if (failure || validationError) throw failure ?? validationError;
      return true;
    } catch (error) {
      this._retainTileShapes([]);
      throw error;
    }
  }

  /** The caller drains the queue before replacing the resident tile shapes. */
  private _retainTileShapes(shapes: readonly { width: number; height: number }[]) {
    const keep = new Set(shapes.map(({ width, height }) => `${width}x${height}`));
    for (const [key, execution] of this._executionCache) {
      if (keep.has(key)) continue;
      this._executionCache.delete(key);
      this._destroyExecution(execution);
    }
  }

  /** Compiles all shape-independent kernels before the model reports ready. */
  async prepare() {
    if (this._disposed) throw new Error('Native OIDN executor is disposed');
    const graph = optimizeModelGraph(this._model, this.subgroupMatrix ? { fuseConvPool: false } : this._convPoolOptions());
    const sourceCount = this._model.inputChannels / 3;
    const nodeSpecs = graph.nodes.map((node) => this._nodePipelineSpec(node, node.id === graph.spec.output));
    const specs: NativePipelineSpec[] = [
      {
        key: `pack/${this.precision}/${sourceCount}`,
        code: createInputPackShader(this.precision, sourceCount)
      },
      ...nodeSpecs
    ];
    await Promise.all(
      specs.map(({ key, code }) => this._pipelineAsync(key, code))
    );
    // Footprints follow the graph that executions run, which can fuse
    // convolution and pooling differently from the subgroup-matrix compile graph.
    const tileGraph = this.subgroupMatrix ? optimizeModelGraph(this._model, this._convPoolOptions()) : graph;
    const tileSpecs = tileGraph === graph
      ? nodeSpecs
      : tileGraph.nodes.map((node) => this._nodePipelineSpec(node, node.id === tileGraph.spec.output));
    this._tileKernels = new Map(tileGraph.nodes.map(({ id }, index) => {
      const { kernel, quad } = tileSpecs[index];
      return [id, { kernel: kernel ?? 'direct', quad: quad ?? false }];
    }));
  }

  protected override _readProfile(
    querySet: OIDNGPUQuerySet,
    resolveBuffer: OIDNGPUBuffer,
    readbackBuffer: OIDNGPUBuffer,
    labels: string[]
  ) {
    this._lastExecutionProfile = (async () => {
      try {
        await (readbackBuffer as OIDNGPUMappableBuffer).mapAsync(MapMode.READ);
        // Little-endian u64 nanoseconds as u32 pairs; differences stay exact.
        const words = new Uint32Array(readbackBuffer.getMappedRange());
        const timestamp = (query: number) =>
          words[query * 2 + 1] * 4294967296 + words[query * 2];
        const layers = labels.map((id, index) => ({
          id,
          durationMs:
            (timestamp(index * 2 + 1) - timestamp(index * 2)) / 1_000_000
        }));
        return {
          totalMs: layers.reduce(
            (sum, layer) => sum + layer.durationMs,
            0
          ),
          layers
        };
      } finally {
        if (readbackBuffer.mapState === 'mapped') {
          readbackBuffer.unmap();
        }
        this._releaseQuerySet(querySet);
        this._releaseBuffer(resolveBuffer);
        this._releaseBuffer(readbackBuffer);
        this._profileOperations--;
      }
    })();
  }

  /**
   * Runs one CPU image. Runs are serialized: the shared readback buffer of
   * a shape cannot be copied into or mapped while a previous map is pending.
   * A queued run submits only after that wait, so `control.scoped` wraps
   * the submission itself.
   */
  async executeCPU(
    interleavedInput: Float32Array,
    width: number,
    height: number,
    control?: CPURunControl
  ): Promise<Float32Array> {
    const previous = this._cpuRun;
    let release!: () => void;
    const current = new Promise<void>((resolve) => { release = resolve; });
    this._cpuRun = current;
    try {
      if (previous) await previous;
      if (control && !control.isActive()) throw new DOMException('The CPU run was cancelled', 'AbortError');
      const scoped = control?.scoped ?? ((submit: () => OIDNGPUMappableBuffer) => submit());
      const readback = scoped(() => this._submitCPU(interleavedInput, width, height));
      return await this._readCPU(readback, width * height);
    } finally {
      if (this._cpuRun === current) this._cpuRun = undefined;
      release();
    }
  }

  /** Uploads, executes and copies one CPU image; returns its readback buffer. */
  private _submitCPU(
    interleavedInput: Float32Array,
    width: number,
    height: number
  ): OIDNGPUMappableBuffer {
    const expectedLength = width * height * this._model.inputChannels;
    if (interleavedInput.length !== expectedLength) {
      throw new Error(
        `Native OIDN CPU input has ${interleavedInput.length} values, expected ${expectedLength}`
      );
    }
    const execution = this._execution(width, height);
    const sourceCount = this._model.inputChannels / 3;
    const pixelCount = width * height;
    if (!execution.cpuInputBuffers) {
      execution.cpuInputBuffers = Array.from({ length: sourceCount }, (_, index) => {
        const buffer = this._device.createBuffer({
          label: `oidn/cpu-input/${width}x${height}/${index}`,
          size: pixelCount * 16,
          usage: BufferUsage.STORAGE | BufferUsage.COPY_DST
        });
        this._resources.track('gpu-buffer', buffer);
        execution.ownedBuffers.push(buffer);
        return buffer;
      });
      execution.cpuReadbackBuffer = this._device.createBuffer({
        label: `oidn/cpu-readback/${width}x${height}`,
        size: pixelCount * 16,
        usage: BufferUsage.COPY_DST | BufferUsage.MAP_READ
      });
      this._resources.track('gpu-buffer', execution.cpuReadbackBuffer);
      execution.ownedBuffers.push(execution.cpuReadbackBuffer);
    }

    for (let source = 0; source < sourceCount; source++) {
      const upload = new Float32Array(pixelCount * 4);
      for (let pixel = 0; pixel < pixelCount; pixel++) {
        const inputOffset =
          pixel * this._model.inputChannels + source * 3;
        const outputOffset = pixel * 4;
        upload[outputOffset] = interleavedInput[inputOffset];
        upload[outputOffset + 1] = interleavedInput[inputOffset + 1];
        upload[outputOffset + 2] = interleavedInput[inputOffset + 2];
      }
      this._device.queue.writeBuffer(
        execution.cpuInputBuffers[source],
        0,
        new Uint8Array(upload.buffer, upload.byteOffset, upload.byteLength)
      );
    }

    const output = super.execute(execution.cpuInputBuffers, width, height);
    const encoder = this._device.createCommandEncoder({
      label: `oidn/cpu-readback/${width}x${height}`
    });
    encoder.copyBufferToBuffer(
      output,
      0,
      execution.cpuReadbackBuffer!,
      0,
      pixelCount * 16
    );
    this._device.queue.submit([encoder.finish()]);
    return execution.cpuReadbackBuffer as OIDNGPUMappableBuffer;
  }

  private async _readCPU(readback: OIDNGPUMappableBuffer, pixelCount: number): Promise<Float32Array> {
    await readback.mapAsync(MapMode.READ);
    const rgba = new Float32Array(readback.getMappedRange());
    const rgb = new Float32Array(pixelCount * 3);
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      rgb[pixel * 3] = rgba[pixel * 4];
      rgb[pixel * 3 + 1] = rgba[pixel * 4 + 1];
      rgb[pixel * 3 + 2] = rgba[pixel * 4 + 2];
    }
    readback.unmap();
    return rgb;
  }
}
