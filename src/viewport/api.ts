import { initWebGPUBackend } from '../backend.js';
import type { DenoiseExecutionInfo, DenoiseStats } from '../UNet.js';
import type { DenoiserSource } from '../main.js';
import { parseTZA, tzaVersion } from '../tza.js';
import { BrowserViewport, readDenoiserWeights, type ViewportOptions, type PreparedViewport } from './browser.js';
import { normalizePriority } from '../denoiserConfig.js';
import { type ViewportFrameParams, type ViewportPixelLayout, type ViewportRole } from './frame.js';
import { allocatedOutput, describeFrame, describeLayout, outputSize, type FloatImage, type SpatialDenoiseInputs, type TemporalDenoiseInputs, type Upscale, type ViewportImageSource } from './images.js';
import { validateViewportModel, type ViewportModel, type ViewportModelKind } from './model.js';
import type { ViewportMemory } from './plan.js';

export type TemporalDenoiserOptions = ViewportOptions;

export interface ViewportDenoiseOptions extends ViewportFrameParams {
  output?: ViewportImageSource;
  exposureView?: ViewportImageSource;
  priority?: ViewportOptions['priority'];
  signal?: AbortSignal;
  profile?: boolean;
}

export interface TemporalDenoiseOptions extends ViewportDenoiseOptions {
  upscale?: Upscale;
}

export interface TemporalPrepareOptions {
  upscale?: Upscale;
  priority?: ViewportOptions['priority'];
  pixels?: Partial<Record<ViewportRole, ViewportPixelLayout>>;
}

export type SpatialPrepareOptions = Omit<TemporalPrepareOptions, 'upscale'>;

export interface ViewportDenoiseResult<O = FloatImage> {
  output: O;
  stats: DenoiseStats;
  memory: ViewportMemory;
  submits: number;
  gpuSubmitMs?: number[];
}

export type TemporalDenoiseResult<O = FloatImage> = ViewportDenoiseResult<O>;

interface Resident {
  key: string;
  workspace: PreparedViewport;
  output?: GPUBuffer;
}

function cancelled() { return new DOMException('The denoise operation was aborted.', 'AbortError'); }

/** Owns one history and workspace. Instances share the runtime's weights and pipelines. */
export class ViewportInstance {
  private resident?: Resident;
  private staged?: Resident;
  private activeWorkspace?: PreparedViewport;
  private disposed = false;
  private busy = false;
  private generation = 0;
  private lastExecution?: DenoiseExecutionInfo;

  constructor(private runtime: BrowserViewport, private kind: ViewportModelKind) {
    runtime.retain();
  }

  getDevice() { return this.runtime.device; }

  createInstance() {
    this.check();
    return new ViewportInstance(this.runtime, this.kind);
  }

  getRuntimeInfo() {
    return { ...this.runtime.getRuntimeInfo(), model: `oidn-3-viewport-${this.kind}`, memory: this.resident?.workspace.memory ?? this.staged?.workspace.memory,
      grid: this.resident?.workspace.grid ?? this.staged?.workspace.grid, lastExecution: this.lastExecution, activeExecutionCount: Number(this.busy) };
  }

  reset() {
    ++this.generation;
    this.resident?.workspace.reset();
    this.staged?.workspace.reset();
    if (this.activeWorkspace !== this.resident?.workspace && this.activeWorkspace !== this.staged?.workspace) this.activeWorkspace?.reset();
  }

  private check() {
    if (this.disposed) throw new Error('Viewport denoiser is disposed');
  }

  private begin() {
    this.check();
    if (this.busy) throw new Error('Viewport denoiser is busy');
    this.busy = true;
  }

  private end() {
    this.busy = false;
    if (this.disposed) this.release();
  }

  private releaseResident(resident: Resident | undefined) {
    resident?.workspace.dispose();
    if (resident?.output) this.runtime.releaseOutput(resident.output);
  }

  private release() {
    this.releaseResident(this.resident);
    this.releaseResident(this.staged);
    this.resident = this.staged = undefined;
    this.runtime.release();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.reset();
    if (!this.busy) this.release();
  }

  private async build(layout: ReturnType<typeof describeLayout>): Promise<Resident> {
    return { key: layout.key, workspace: await this.runtime.prepare(layout.normalized) };
  }

  async prepareForImage(width: number, height: number, options: TemporalPrepareOptions = {}) {
    this.begin();
    try {
      normalizePriority(options, this.runtime.priority);
      const input = [width, height] as const;
      const layout = describeLayout(this.kind, input, outputSize(input, options.upscale), options.pixels);
      if (this.resident?.key === layout.key || this.staged?.key === layout.key) return;
      const staged = await this.build(layout);
      this.releaseResident(this.staged);
      this.staged = staged;
      this.check();
    } finally {
      this.end();
    }
  }

  private async select(layout: ReturnType<typeof describeLayout>) {
    if (this.resident?.key === layout.key) return this.resident;
    if (this.staged?.key === layout.key) return this.staged;
    return this.build(layout);
  }

  async denoise<O extends ViewportImageSource>(inputs: SpatialDenoiseInputs | TemporalDenoiseInputs,
    options: TemporalDenoiseOptions & { output: O }): Promise<ViewportDenoiseResult<O>>;
  async denoise(inputs: SpatialDenoiseInputs | TemporalDenoiseInputs, options?: TemporalDenoiseOptions & { output?: undefined }): Promise<ViewportDenoiseResult>;
  async denoise(inputs: SpatialDenoiseInputs | TemporalDenoiseInputs, options?: TemporalDenoiseOptions): Promise<ViewportDenoiseResult<ViewportImageSource>>;
  async denoise(inputs: SpatialDenoiseInputs | TemporalDenoiseInputs, options: TemporalDenoiseOptions = {}): Promise<ViewportDenoiseResult<ViewportImageSource>> {
    options = { ...options };
    if (options.signal?.aborted) throw cancelled();
    this.begin();
    const generation = this.generation;
    const check = () => {
      if (options.signal?.aborted || generation !== this.generation) throw cancelled();
    };
    const start = performance.now();
    let resident: Resident | undefined;
    try {
      check();
      const frame = describeFrame(this.kind, inputs, options.output, options.upscale, options.exposureView);
      resident = await this.select(frame);
      check();
      let output = frame.output;
      if (!output && frame.gpu) {
        resident.output ??= await this.runtime.allocateOutput(frame.normalized.pixels.output.bytes);
        check();
        output = { buffer: resident.output };
      }
      this.activeWorkspace = resident.workspace;
      const result = await resident.workspace.run({ ...options, images: { ...frame.images, output }, exposureView: frame.exposureView });
      // The workspace commits history immediately before resolving its run.
      // An abort after that commit cannot roll the frame back.
      if (generation !== this.generation) throw cancelled();
      if (resident !== this.resident) {
        this.releaseResident(this.resident);
        this.resident = resident;
        if (resident === this.staged) this.staged = undefined;
      }
      const stats: DenoiseStats = { route: result.regions === 1 ? 'whole' : 'tiles', parts: result.regions,
        durationMs: performance.now() - start, submitMs: result.submitMs };
      const { columns, rows, overlap, inputPixelCount, inputShapeCount } = resident.workspace.grid;
      this.lastExecution = { ...stats, width: frame.normalized.input[0], height: frame.normalized.input[1],
        columns, rows, overlap, inputPixelCount, inputShapeCount, tileCount: stats.parts, tileTimeMs: stats.submitMs,
        tileColumns: columns, tileRows: rows, tileOverlap: overlap };
      return { output: options.output ?? allocatedOutput(result.output as Parameters<typeof allocatedOutput>[0], frame.normalized),
        stats, memory: result.memory, submits: result.submits, gpuSubmitMs: result.gpuSubmitMs };
    } finally {
      this.activeWorkspace = undefined;
      if (resident && resident !== this.resident && resident !== this.staged) this.releaseResident(resident);
      this.end();
    }
  }
}

export type TemporalDenoiserRuntimeInfo = ReturnType<ViewportInstance['getRuntimeInfo']>;

export class TemporalDenoiser {
  /** @internal */
  constructor(private instance: ViewportInstance) {}

  getDevice() { return this.instance.getDevice(); }
  createInstance(): TemporalDenoiser { return new TemporalDenoiser(this.instance.createInstance()); }
  getRuntimeInfo(): TemporalDenoiserRuntimeInfo { return this.instance.getRuntimeInfo(); }
  reset() { this.instance.reset(); }
  prepareForImage(width: number, height: number, options?: TemporalPrepareOptions) {
    return this.instance.prepareForImage(width, height, options);
  }
  denoise<O extends ViewportImageSource>(inputs: TemporalDenoiseInputs, options: TemporalDenoiseOptions & { output: O }): Promise<TemporalDenoiseResult<O>>;
  denoise(inputs: TemporalDenoiseInputs & { color: GPUTexture | FloatImage<GPUBuffer | GPUTexture> }, options?: TemporalDenoiseOptions & { output?: undefined }): Promise<TemporalDenoiseResult<FloatImage<GPUBuffer>>>;
  denoise(inputs: TemporalDenoiseInputs & { color: FloatImage<Float32Array> }, options?: TemporalDenoiseOptions & { output?: undefined }): Promise<TemporalDenoiseResult<FloatImage<Float32Array>>>;
  denoise(inputs: TemporalDenoiseInputs & { color: FloatImage<Uint16Array> }, options?: TemporalDenoiseOptions & { output?: undefined }): Promise<TemporalDenoiseResult<FloatImage<Uint16Array>>>;
  denoise(inputs: TemporalDenoiseInputs, options?: TemporalDenoiseOptions & { output?: undefined }): Promise<TemporalDenoiseResult>;
  denoise(inputs: TemporalDenoiseInputs, options?: TemporalDenoiseOptions): Promise<TemporalDenoiseResult<ViewportImageSource>>;
  denoise(inputs: TemporalDenoiseInputs, options?: TemporalDenoiseOptions): Promise<TemporalDenoiseResult<ViewportImageSource>> {
    return this.instance.denoise(inputs, options);
  }
  dispose() { this.instance.dispose(); }
}

export function createViewportInstance(device: GPUDevice, model: ViewportModel, options: ViewportOptions) {
  const tileSize = options.tileSize && [options.tileSize[0], options.tileSize[1]] as const;
  return new ViewportInstance(new BrowserViewport(device, model, { ...options, tileSize }), model.spec.kind);
}

export async function loadTemporalDenoiser(source: DenoiserSource, options: TemporalDenoiserOptions = {}): Promise<TemporalDenoiser> {
  const bytes = await readDenoiserWeights(source);
  if (tzaVersion(bytes) !== 3) throw new Error('loadTemporalDenoiser requires OIDN 3 Temporal weights');
  const model = validateViewportModel(parseTZA(bytes));
  if (model.spec.kind !== 'temporal') throw new Error('Spatial weights require loadDenoiser');
  return new TemporalDenoiser(createViewportInstance(options.device ?? await initWebGPUBackend(), model, options));
}
