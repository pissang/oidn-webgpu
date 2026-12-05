import { optimizeModelGraph, planModelExecution } from './graphOptimizer.js';
import { LayeredExecution } from './layeredExecution.js';
import {
  LAYERED_BANDS, LAYERED_PARAM_ALLOWANCE, layeredMinimumArena, planLayeredImage, splitLayeredDispatches
} from './layeredPlan.js';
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
import type { ValidatedUNetModel } from './modelSpec';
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

/**
 * Native, model-driven OIDN U-Net executor for browser WebGPU devices. The
 * device must also provide the asynchronous WebGPU operations.
 */
export class NativeUNetExecutor extends NativeUNetCore {
  private _lastExecutionProfile?: Promise<NativeUNetExecutionProfile>;
  private _tileKernels?: Map<string, { kernel: NativeUNetKernel; quad: boolean }>;
  private _layered?: LayeredExecution;
  private _layeredRejected?: { width: number; height: number; bands: Set<number> };
  private _layeredMiss?: { width: number; height: number; budget: number; band?: number };

  constructor(
    device: GPUDevice,
    model: ValidatedUNetModel,
    options?: NativeUNetOptions
  ) {
    super(asOIDNDevice(device), model, options, true);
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
      const { kernel, quad } = kernels.get(node.id)!;
      const [x, y, z] = this._nodeDispatchGroups(node, outputShape, kernel, quad, 0);
      maxWorkgroups = Math.max(maxWorkgroups, x, y, z);
    }
    return { bytes, largestStorageBuffer, maxWorkgroups };
  }

  /** @internal Prepares the browser's row-ranged graph before any dispatch. */
  prepareLayered(
    width: number,
    height: number,
    budget: number,
    hdr: boolean,
    transfer: HDRTransfer,
    isActive: () => boolean,
    releaseTileOutput: () => void,
    bandOverride?: number
  ) {
    const device = this._device as unknown as GPUDevice;
    const { limits } = device;
    const stride = LayeredExecution.uniformStride(limits);
    const weightBytes = this.weightBuffers.reduce((bytes, buffer) => bytes + buffer.size, 0);
    const total = ({ arenaBytes, outputBytes, jobs }: LayeredExecution['plan']) =>
      weightBytes + arenaBytes + outputBytes + Math.max(LAYERED_PARAM_ALLOWANCE, stride * jobs.length);
    const active = this._layered;
    if (active && active.width === width && active.height === height &&
        (bandOverride === undefined || bandOverride === active.plan.band) && total(active.plan) <= budget) {
      return active;
    }
    const miss = this._layeredMiss;
    if (miss?.width === width && miss.height === height && miss.budget === budget && miss.band === bandOverride) return undefined;
    const image = planModelExecution(
      this._model, Math.ceil(width / 16) * 16, Math.ceil(height / 16) * 16, this._convPoolOptions()
    );
    const minimum = layeredMinimumArena(image, limits.minStorageBufferOffsetAlignment);
    const fixed = weightBytes + Math.max(80, width * height * 16) + LAYERED_PARAM_ALLOWANCE;
    if (minimum === undefined || minimum > limits.maxBufferSize || minimum + fixed > budget) {
      this._layeredMiss = { width, height, budget, band: bandOverride };
      return undefined;
    }
    return this._allocateLayered(image, width, height, budget, hdr, transfer, isActive, releaseTileOutput, bandOverride);
  }

  private async _allocateLayered(
    image: ReturnType<typeof planModelExecution>,
    width: number,
    height: number,
    budget: number,
    hdr: boolean,
    transfer: HDRTransfer,
    isActive: () => boolean,
    releaseTileOutput: () => void,
    bandOverride?: number
  ) {
    const device = this._device as unknown as GPUDevice;
    const { limits } = device;
    const stride = LayeredExecution.uniformStride(limits);
    const weightBytes = this.weightBuffers.reduce((bytes, buffer) => bytes + buffer.size, 0);
    let rejected = this._layeredRejected;
    if (rejected?.width !== width || rejected.height !== height) {
      rejected = this._layeredRejected = { width, height, bands: new Set() };
    }
    const large = this._model.spec.family === 'oidn-unet-large';
    const forceMiddleRows = large && width * height >= 1920 * 1080;
    const availableBands = large && width === 1920 && height === 1080 ? LAYERED_BANDS.slice(1) : LAYERED_BANDS;
    for (const band of bandOverride === undefined ? availableBands : [bandOverride]) {
      if (rejected.bands.has(band)) continue;
      const layout = planLayeredImage(image, width, height, band, limits.minStorageBufferOffsetAlignment);
      if (!layout) return undefined;
      const plan = splitLayeredDispatches(layout, forceMiddleRows);
      const peak = weightBytes + plan.arenaBytes + plan.outputBytes +
        Math.max(LAYERED_PARAM_ALLOWANCE, stride * plan.jobs.length);
      if (peak > budget || plan.arenaBytes > limits.maxBufferSize ||
          plan.largestBinding > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) ||
          stride * plan.jobs.length > limits.maxBufferSize) continue;

      const jobs = LayeredExecution.describe(plan, width, height, hdr, transfer, (node, shape) => {
        const spec = this._nodePipelineSpec(node, node.id === image.spec.output);
        const convId = node.op === 'fusedConvReluMaxPool2d' || node.op === 'fusedUpsampleConcatConv2d'
          ? node.conv.id : node.id;
        const packed = this._packedConvs.get(convId);
        return {
          spec, dispatch: this._nodeDispatchGroups(node, shape, spec.kernel ?? 'direct', spec.quad ?? false, 0),
          weights: packed?.weights as GPUBuffer | undefined, bias: packed?.bias as GPUBuffer | undefined
        };
      });
      if (jobs.some(({ groups }) => groups.some((count) => count > limits.maxComputeWorkgroupsPerDimension))) continue;
      const specs = new Map(jobs.map(({ pipeline }) => [pipeline.key, pipeline]));
      const pipelines = new Map(await Promise.all([...specs.values()].map(async ({ key, code }) =>
        [key, await this._pipelineAsync(key, code) as GPUComputePipeline] as const
      )));
      await device.queue.onSubmittedWorkDone();
      if (!isActive() || this._disposed) return undefined;
      this._destroyLayered();
      this._retainTileShapes([]);
      releaseTileOutput();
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
      if (workspace && !oom && !validation && isActive() && !this._disposed) {
        this._layered = workspace;
        return workspace;
      }
      if (workspace) workspace.dispose();
      else this._releaseBuffer(output);
      if (oom) {
        rejected.bands.add(band);
        continue;
      }
      if (failure || validation) throw failure ?? validation;
      return undefined;
    }
    this._layeredMiss = { width, height, budget, band: bandOverride };
    return undefined;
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
    if (this.kernelSetting === 'auto') {
      this._tileKernels = new Map(graph.nodes.map(({ id }, index) => {
        const { kernel, quad } = nodeSpecs[index];
        return [id, { kernel: kernel ?? 'direct', quad: quad ?? false }];
      }));
    }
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

  /** Executes interleaved CPU image data through the native GPU runtime. */
  async executeCPU(
    interleavedInput: Float32Array,
    width: number,
    height: number
  ): Promise<Float32Array> {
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
    await (execution.cpuReadbackBuffer as OIDNGPUMappableBuffer).mapAsync(MapMode.READ);
    const rgba = new Float32Array(
      execution.cpuReadbackBuffer!.getMappedRange()
    );
    const rgb = new Float32Array(pixelCount * 3);
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      rgb[pixel * 3] = rgba[pixel * 4];
      rgb[pixel * 3 + 1] = rgba[pixel * 4 + 1];
      rgb[pixel * 3 + 2] = rgba[pixel * 4 + 2];
    }
    execution.cpuReadbackBuffer!.unmap();
    return rgb;
  }
}
