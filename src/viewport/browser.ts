import { compileBrowserPipeline } from '../browserPipeline.js';
import { DeviceLossMonitor } from '../denoiseSession.js';
import { summarizeTimes } from '../denoiseRun.js';
import { normalizePriority } from '../denoiserConfig.js';
import { scopedGPUWork } from '../gpuErrorScope.js';
import type { OIDNGPUAsyncDevice, OIDNGPUBuffer, OIDNGPUComputePassEncoder, OIDNGPUComputePipeline, OIDNGPUDevice } from '../gpuTypes.js';
import { selectSubgroupMatrixConfig } from '../kernels/subgroupMatrix.js';
import { LayeredPacing } from '../layeredPacing.js';
import type { DenoiserSource } from '../main.js';
import { OIDNResourceTracker } from '../resourceTracker.js';
import type { Priority, SubmitTimes } from '../UNet.js';
import { encodeViewportPass, ViewportWorkspace, type ViewportBinding } from './execution.js';
import {
  initialViewportHistory, viewportFrameConstants, type FrameLayout,
  type ViewportFrameParams, type ViewportRole
} from './frame.js';
import type { ViewportModel } from './model.js';
import { planViewportFrame, viewportWeights, type ViewportGrid, type ViewportMemory, type ViewportPlan, type ViewportPlanOptions } from './plan.js';
import { ViewportProfile } from './profile.js';
import {
  allocateViewportTextureStaging, encodeViewportTextureCopies, releaseViewportTextureStaging, ViewportTextureCopies,
  type ViewportTextureImage, type ViewportTextureStaging
} from './texture.js';

export interface ViewportOptions extends Omit<ViewportPlanOptions, 'matrix' | 'shaderF16' | 'tiled'> {
  device?: GPUDevice;
  priority?: Priority;
  targetSubmitMs?: number;
}

export type ViewportImage = Float32Array | Uint16Array | { buffer: GPUBuffer; offset?: number };
export type ViewportInputImage = ViewportImage | ViewportTextureImage;
type ImageRoles = Partial<Record<Exclude<ViewportRole, 'exposure' | 'output'>, ViewportInputImage>> &
  { output?: ViewportImage | ViewportTextureImage };

export interface ViewportFrame extends ViewportFrameParams {
  images: ImageRoles;
  exposureView?: ViewportInputImage;
  priority?: Priority;
  signal?: AbortSignal;
  profile?: boolean;
}

export interface ViewportResult {
  output: ViewportImage | ViewportTextureImage;
  submitMs: SubmitTimes;
  memory: ViewportMemory;
  regions: number;
  submits: number;
  longestSubmitMs: number;
  durationMs: number;
  gpuSubmitMs?: number[];
}

export interface PreparedViewport {
  readonly memory: ViewportMemory;
  readonly grid: ViewportGrid;
  run(frame: ViewportFrame): Promise<ViewportResult>;
  reset(): void;
  dispose(): void;
}

class ViewportCancelled extends Error {
  override name = 'AbortError';
}

class ViewportGPUError extends Error {}

function isGPUImage(image: ViewportInputImage | undefined): image is { buffer: GPUBuffer; offset?: number } {
  return image !== undefined && !ArrayBuffer.isView(image) && 'buffer' in image;
}

function isTextureImage(image: ViewportInputImage | undefined): image is ViewportTextureImage {
  return image !== undefined && !ArrayBuffer.isView(image) && 'texture' in image;
}

async function checkedGPU<T>(device: GPUDevice, work: () => T) {
  const errors: Promise<GPUError | null>[] = [];
  try {
    return scopedGPUWork(device, errors, work);
  } finally {
    const error = (await Promise.all(errors)).find(item => item !== null);
    if (error) throw new ViewportGPUError(error.message);
  }
}

export class BrowserViewport {
  private readonly tracker = new OIDNResourceTracker();
  private readonly weights = new Map<string, ViewportBinding>();
  private readonly pipelines = new Map<string, OIDNGPUComputePipeline>();
  private readonly packed: ReturnType<typeof viewportWeights>;
  private readonly prepared = new Set<BrowserPrepared>();
  readonly loss: DeviceLossMonitor;
  readonly textures: ViewportTextureCopies;
  readonly priority: Priority;
  readonly target: number;
  private disposed = false;
  private instances = 0;
  private building = 0;
  private preparation: Promise<unknown> = Promise.resolve();

  private model: ViewportModel | undefined;

  constructor(readonly device: GPUDevice, model: ViewportModel, private options: ViewportOptions) {
    this.model = model;
    this.loss = new DeviceLossMonitor(device);
    this.textures = new ViewportTextureCopies(device);
    this.priority = normalizePriority(options, 'responsive');
    this.target = options.targetSubmitMs ?? 12;
    if (!(Number.isFinite(this.target) && this.target > 0)) throw new Error('Viewport targetSubmitMs must be positive and finite');
    const matrix = selectSubgroupMatrixConfig(device as unknown as OIDNGPUDevice);
    this.packed = viewportWeights(model, device.limits, {
      ...options, matrix, tiled: true, shaderF16: device.features.has('shader-f16')
    });
    observeViewportDevice(device, new WeakRef(this));
  }

  retain() {
    if (this.disposed) throw new Error('Viewport denoiser is disposed');
    this.instances++;
  }

  release() {
    if (--this.instances === 0) this.dispose();
  }

  async allocateOutput(bytes: number) {
    let buffer: GPUBuffer | undefined;
    try {
      await checkedGPU(this.device, () => {
        buffer = this.device.createBuffer({ label: 'viewport/output', size: bytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      });
      return this.tracker.track('gpu-buffer', buffer!);
    } catch (error) {
      buffer?.destroy();
      throw error;
    }
  }

  releaseOutput(buffer: GPUBuffer) {
    this.tracker.release('gpu-buffer', buffer, () => buffer.destroy());
  }

  getRuntimeInfo() {
    return { priority: this.priority, targetSubmitMs: this.target, resources: this.tracker.snapshot(),
      pipelines: this.pipelines.size + this.textures.size, dot: this.packed.dot };
  }

  async prepare(layout: FrameLayout) {
    if (!this.model || this.disposed) throw new Error('Viewport denoiser is disposed');
    const preparation = this.preparation.then(() => this.prepareWorkspace(layout));
    this.preparation = preparation.then(() => undefined, () => undefined);
    return preparation;
  }

  private async prepareWorkspace(layout: FrameLayout) {
    if (this.disposed || !this.model) throw new Error('Viewport denoiser is disposed');
    const plan = planViewportFrame(this.model, layout, this.device.limits, this.options, this.packed, this.pipelines.size === 0);
    let workspace: ViewportWorkspace | undefined;
    const weights = new Map(this.weights);
    const pipelines = new Map(this.pipelines);
    this.building++;
    try {
      await this.compile(plan, layout, pipelines);
      if (this.disposed) throw new Error('Viewport denoiser is disposed');
      await checkedGPU(this.device, () => {
        workspace = new ViewportWorkspace(this.device as unknown as OIDNGPUDevice,
          plan, this.tracker, weights, pipelines);
      });
      if (this.disposed || !workspace) throw new Error('Viewport denoiser is disposed');
      const prepared = new BrowserPrepared(this, layout, workspace, () => {
        this.prepared.delete(prepared);
        this.releaseWeights();
      });
      this.prepared.add(prepared);
      for (const [name, weight] of weights) this.weights.set(name, weight);
      for (const [code, pipeline] of pipelines) this.pipelines.set(code, pipeline);
      return prepared;
    } catch (error) {
      workspace?.dispose();
      for (const [name, { buffer }] of weights) {
        if (!this.weights.has(name)) this.tracker.release('gpu-buffer', buffer, () => buffer.destroy());
      }
      throw error;
    } finally {
      this.building--;
      this.releaseWeights();
    }
  }

  private async compile(plan: ViewportPlan, layout: FrameLayout, pipelines: Map<string, OIDNGPUComputePipeline>) {
    const pending = new Map<string, Promise<OIDNGPUComputePipeline>>();
    let textures: ReturnType<ViewportTextureCopies['prepare']> | undefined;
    await checkedGPU(this.device, () => {
      textures = this.textures.prepare(layout);
      void textures.catch(() => {});
      const device = this.device as unknown as OIDNGPUAsyncDevice;
      const jobs = plan.prewarm.length ? plan.jobs.concat(plan.prewarm) : plan.jobs;
      for (const { label, code } of jobs) {
        if (pipelines.has(code) || pending.has(code)) continue;
        const promise = compileBrowserPipeline(device, 'viewport/' + label, code);
        pending.set(code, promise);
        void promise.catch(() => {});
      }
    });
    const [copies] = await Promise.all([
      textures, Promise.all([...pending].map(async ([code, promise]) => pipelines.set(code, await promise)))
    ]);
    if (copies) this.textures.remember(copies);
  }

  private releaseWeights() {
    if (!this.disposed || this.prepared.size || this.building) return;
    for (const { buffer } of this.weights.values()) this.tracker.release('gpu-buffer', buffer, () => buffer.destroy());
    this.weights.clear();
    this.pipelines.clear();
    this.textures.clear();
    this.model = undefined;
    this.packed.weights.length = 0;
  }

  dispose() {
    this.disposed = true;
    for (const prepared of this.prepared) prepared.dispose();
    this.releaseWeights();
  }
}

function observeViewportDevice(device: GPUDevice, viewport: WeakRef<BrowserViewport>) {
  const dispose = () => viewport.deref()?.dispose();
  void device.lost.then(dispose, dispose);
}

class BrowserPrepared implements PreparedViewport {
  private history = initialViewportHistory();
  private generation = 0;
  private disposed = false;
  private busy = false;
  private readonly pacing = new LayeredPacing();
  private cold = true;
  private textureBuffers = new Map<ViewportRole, ViewportTextureStaging>();
  private readonly bindings = new Map<number, {
    views: ReadonlyMap<string, ViewportBinding>;
    dispatches: ReturnType<ViewportWorkspace['bind']>;
  }>();

  constructor(
    private owner: BrowserViewport, private layout: FrameLayout,
    private workspace: ViewportWorkspace, private onDispose: () => void
  ) {}

  get memory() { return this.workspace.plan.memory; }
  get grid() { return this.workspace.plan.grid; }

  reset() {
    ++this.generation;
    this.history = initialViewportHistory();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.reset();
    if (!this.busy) this.release();
  }

  private release() {
    this.bindings.clear();
    for (const staging of this.textureBuffers.values()) releaseViewportTextureStaging(staging);
    this.textureBuffers.clear();
    this.workspace.dispose();
    this.onDispose();
  }

  async run(frame: ViewportFrame): Promise<ViewportResult> {
    if (this.disposed) throw new Error('Viewport workspace is disposed');
    if (this.busy) throw new Error('Viewport workspace is busy');
    this.busy = true;
    const generation = this.generation;
    const { device } = this.owner;
    const start = performance.now();
    const staging: GPUBuffer[] = [];
    let temporaryOutput: GPUTexture | undefined;
    let outputDestination: GPUTexture | undefined;
    const textureBuffers = new Map<ViewportRole, ViewportTextureStaging>();
    let submitted = false;
    let profile: ViewportProfile | undefined;
    let loss: unknown;
    const deregister = this.owner.loss.register(reason => { loss = reason; });
    const check = () => {
      if (loss) throw loss;
      if (this.owner.loss.lost) throw new Error('WebGPU device lost');
      if (frame.signal?.aborted || generation !== this.generation) throw new ViewportCancelled('Viewport frame cancelled');
    };

    try {
      check();
      const priority = normalizePriority(frame, this.owner.priority);
      const temporal = this.layout.kind === 'temporal';
      const state = temporal ? this.history : initialViewportHistory();
      const constants = viewportFrameConstants(frame, state, frame.exposureView !== undefined);
      const resultImage = frame.images.output ?? (this.layout.pixels.output.format === 'float16'
        ? new Uint16Array(this.layout.pixels.output.bytes / 2) : new Float32Array(this.layout.pixels.output.bytes / 4));
      const binding = new Map<string, ViewportBinding>();

      let outputCopy: ReturnType<ViewportTextureCopies['bindOutput']> | undefined;
      const copies: ReturnType<ViewportTextureCopies['bind']>[] = [];
      const dispatches = await checkedGPU(device, () => {
        if (frame.profile && device.features.has('timestamp-query')) {
          profile = new ViewportProfile(device, this.workspace.plan.jobs.length);
        }
        for (const role of this.layout.roles) {
          const image = role === 'output' ? resultImage : role === 'exposure' ? frame.exposureView : frame.images[role];
          if (role === 'output' && isTextureImage(image)) {
            const layout = this.layout.pixels.output;
            let staged = this.textureBuffers.get(role);
            if (!staged) {
              staged = allocateViewportTextureStaging(device, role, layout, this.layout.output);
              textureBuffers.set(role, staged);
            }
            const texture = image.texture;
            if (!(texture.usage & GPUTextureUsage.STORAGE_BINDING) && texture.usage & GPUTextureUsage.COPY_DST) {
              if (texture.dimension !== '2d' || texture.depthOrArrayLayers !== 1 || texture.sampleCount !== 1 ||
                  texture.width !== this.layout.output[0] || texture.height !== this.layout.output[1]) {
                throw new Error('Invalid Viewport output texture');
              }
              temporaryOutput = device.createTexture({ label: 'viewport/output-copy', size: [texture.width, texture.height],
                format: texture.format, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
              outputDestination = texture;
            }
            outputCopy = this.owner.textures.bindOutput(temporaryOutput ?? texture, staged, layout, this.layout.output);
            binding.set(role, { buffer: staged.buffer as unknown as OIDNGPUBuffer, size: layout.bytes });
          } else binding.set(role, this.bindImage(role, image, staging, copies, textureBuffers));
        }
        const parity = temporal ? state.parity : 0;
        const cached = !staging.length ? this.bindings.get(parity) : undefined;
        if (cached && [...binding].every(([role, view]) => {
          const previous = cached.views.get(role);
          return previous?.buffer === view.buffer && previous.offset === view.offset && previous.size === view.size;
        })) return cached.dispatches;
        return this.workspace.bind(binding, parity);
      });
      check();
      for (const [role, buffer] of textureBuffers) this.textureBuffers.set(role, buffer);
      textureBuffers.clear();
      if (!staging.length) this.bindings.set(temporal ? state.parity : 0, { views: binding, dispatches });
      const { jobs, regions } = this.workspace.plan;
      let first = 0;
      let submits = 0;
      let longestSubmitMs = 0;
      const times: number[] = [];
      let readback: GPUBuffer | undefined;
      while (first < jobs.length) {
        check();
        const paced = priority === 'responsive' ? this.pacing.next(jobs, first, this.owner.target) : undefined;
        const end = paced ? Math.min(paced.end, this.cold && first < 8 ? first + 1 : jobs.length) : jobs.length;
        const batchStart = performance.now();
        await checkedGPU(device, () => {
          if (first === 0) {
            const buffer = this.workspace.buffers.get('frame')!.buffer as unknown as GPUBuffer;
            device.queue.writeBuffer(buffer, 0, constants.bytes as Uint8Array<ArrayBuffer>);
          }
          const encoder = device.createCommandEncoder({ label: 'viewport' });
          if (first === 0) encodeViewportTextureCopies(encoder, copies);
          const pass = encoder.beginComputePass({ label: 'viewport/frame', timestampWrites: profile?.writes() });
          encodeViewportPass(pass as unknown as OIDNGPUComputePassEncoder, dispatches, first, end);
          pass.end();
          profile?.encode(encoder, submits);
          if (end === jobs.length && outputCopy) {
            encodeViewportTextureCopies(encoder, [outputCopy]);
            if (temporaryOutput && outputDestination) encoder.copyTextureToTexture({ texture: temporaryOutput },
              { texture: outputDestination }, [this.layout.output[0], this.layout.output[1]]);
          }
          if (end === jobs.length && ArrayBuffer.isView(resultImage)) {
            const size = this.layout.pixels.output.bytes;
            readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            staging.push(readback);
            encoder.copyBufferToBuffer(binding.get('output')!.buffer as unknown as GPUBuffer, 0, readback, 0, size);
          }
          device.queue.submit([encoder.finish()]);
          submitted = true;
        });
        await device.queue.onSubmittedWorkDone();
        check();
        const elapsed = performance.now() - batchStart;
        longestSubmitMs = Math.max(longestSubmitMs, elapsed);
        times.push(elapsed);
        if (paced) {
          this.pacing.observe(end === paced.end ? paced : this.pacing.next(jobs.slice(0, end), first, this.owner.target), elapsed);
          if (end === jobs.length) this.cold = false;
          else await new Promise<void>(resolve => setTimeout(resolve, 0));
        }
        first = end;
        submits++;
      }
      if (readback && ArrayBuffer.isView(resultImage)) {
        await readback.mapAsync(GPUMapMode.READ);
        check();
        new Uint8Array(resultImage.buffer, resultImage.byteOffset, this.layout.pixels.output.bytes)
          .set(new Uint8Array(readback.getMappedRange()));
        readback.unmap();
      }
      const gpuSubmitMs = await profile?.milliseconds(submits);
      check();
      if (temporal) this.history = constants.next;
      return { output: resultImage, submitMs: summarizeTimes(times), memory: this.memory, regions, submits, longestSubmitMs,
        durationMs: performance.now() - start, gpuSubmitMs };
    } catch (error) {
      if (submitted) await device.queue.onSubmittedWorkDone().catch(() => {});
      if (loss || this.owner.loss.lost || (submitted && error instanceof ViewportGPUError)) this.reset();
      throw error;
    } finally {
      deregister();
      profile?.dispose();
      for (const buffer of staging) buffer.destroy();
      temporaryOutput?.destroy();
      for (const staging of textureBuffers.values()) releaseViewportTextureStaging(staging);
      this.busy = false;
      if (this.disposed) this.release();
    }
  }

  private bindImage(
    role: ViewportRole, image: ViewportInputImage | undefined, staging: GPUBuffer[],
    copies: ReturnType<ViewportTextureCopies['bind']>[], newBuffers: Map<ViewportRole, ViewportTextureStaging>
  ): ViewportBinding {
    const { device } = this.owner;
    const layout = this.layout.pixels[role];
    if (isGPUImage(image)) {
      const { buffer, offset = 0 } = image;
      if (!Number.isSafeInteger(offset) || offset < 0 || offset % device.limits.minStorageBufferOffsetAlignment !== 0 ||
          offset + layout.bytes > buffer.size || !(buffer.usage & GPUBufferUsage.STORAGE) || buffer.mapState !== 'unmapped') {
        throw new Error(`Invalid Viewport GPU view for ${role}`);
      }
      return { buffer: buffer as unknown as OIDNGPUBuffer, offset, size: layout.bytes };
    }
    if (isTextureImage(image)) {
      if (role === 'output') throw new Error('Viewport output requires a buffer or host array');
      const size = role === 'exposure' ? [1, 1] as const : this.layout.input;
      let staged = this.textureBuffers.get(role);
      if (!staged) {
        staged = allocateViewportTextureStaging(device, role, layout, size);
        newBuffers.set(role, staged);
      }
      copies.push(this.owner.textures.bind(image, staged, layout, size));
      return { buffer: staged.buffer as unknown as OIDNGPUBuffer, size: layout.bytes };
    }
    if (!image) {
      if (role !== 'exposure') throw new Error(`Missing Viewport input ${role}`);
      // The reducer never samples the dummy when no GPU exposure is selected.
      return { buffer: this.workspace.buffers.get('frame')!.buffer, size: 4 };
    }
    const output = role === 'output';
    if (image && (image.byteLength < layout.bytes ||
        (layout.format === 'float16' ? !(image instanceof Uint16Array) : !(image instanceof Float32Array)))) {
      throw new Error(`Invalid Viewport host array for ${role}`);
    }
    const buffer = device.createBuffer({
      label: 'viewport/host/' + role, size: layout.bytes, mappedAtCreation: !output && !!image,
      usage: GPUBufferUsage.STORAGE | (output ? GPUBufferUsage.COPY_SRC : 0)
    });
    staging.push(buffer);
    if (image && !output) {
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(image.buffer, image.byteOffset, layout.bytes));
      buffer.unmap();
    }
    return { buffer: buffer as unknown as OIDNGPUBuffer, size: layout.bytes };
  }
}

export async function readDenoiserWeights(source: DenoiserSource): Promise<ArrayBuffer> {
  if (typeof source === 'string' || source instanceof URL) {
    const response = await fetch(source);
    if (!response.ok) throw new Error(`Failed to load denoiser weights from ${String(source)}: HTTP ${response.status}`);
    return response.arrayBuffer();
  }
  if (source instanceof Uint8Array) {
    if (source.buffer instanceof ArrayBuffer && source.byteOffset === 0 && source.byteLength === source.buffer.byteLength) return source.buffer;
    return new Uint8Array(source).buffer;
  }
  return source;
}
