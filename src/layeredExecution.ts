import type { ExecutableModelNode, ModelValueShape } from './graphOptimizer.js';
import { layeredWork, layerInputs, type LayeredJob, type LayeredPlan } from './layeredPlan.js';
import { LayeredPacing } from './layeredPacing.js';
import { layoutKey, type KernelLayout } from './kernels/layout.js';
import { ARENA_LAYOUT, rowGroups, rowLayout, spansEntireLayer } from './layeredShaders.js';
import type { NativePipelineSpec, NativeUNetExecutionProfile } from './nativeUNetCore.js';
import { createLayeredOutputShader, createPackedInputShader, type HDRTransfer } from './process.js';
import type { OIDNResourceTracker } from './resourceTracker.js';

type Dispatch = [number, number, number];

interface NodePipeline {
  spec: NativePipelineSpec;
  dispatch: Dispatch;
  weights?: GPUBuffer;
  bias?: GPUBuffer;
}

interface JobSpec {
  job: LayeredJob;
  pipeline: NativePipelineSpec;
  /** Conversion jobs: the variant that denoises the alpha channel. */
  alpha?: NativePipelineSpec;
  groups: Dispatch;
  /** u32 uniform words; the conversion jobs end with the f32 HDR input scale. */
  params: number[];
  /** Conversion jobs: the word of `params` that holds the input scale. */
  scaleWord?: number;
  node?: NodePipeline;
}

const blocks = (shape: ModelValueShape) => Math.ceil(shape.channels / 4);
const groups2D = (width: number, height: number): Dispatch => [Math.ceil(width / 8), Math.ceil(height / 8), 1];

/** WebGPU's largest query set; a long strip layout spreads its passes over several. */
const MAX_QUERY_SET_COUNT = 4096;

class LayeredProfile {
  private readonly _queries: GPUQuerySet[] = [];
  private readonly _resolve!: GPUBuffer;
  private readonly _readback!: GPUBuffer;
  private readonly _indices = new Map<number, { index: number; id: string }>();

  constructor(device: GPUDevice, private readonly _resources: OIDNResourceTracker, jobs: readonly LayeredJob[]) {
    for (const [jobIndex, job] of jobs.entries()) {
      const node = job.node?.node;
      if (!node) continue;
      const id = node.op === 'fusedConvReluMaxPool2d' ? `${node.conv.id}+${node.id}` : node.id;
      this._indices.set(jobIndex, { index: this._indices.size * 2, id });
    }
    const count = this._indices.size * 2;
    try {
      for (let first = 0; first < count; first += MAX_QUERY_SET_COUNT) {
        this._queries.push(_resources.track('gpu-query-set', device.createQuerySet({
          type: 'timestamp', count: Math.min(MAX_QUERY_SET_COUNT, count - first)
        })));
      }
      this._resolve = _resources.track('gpu-buffer', device.createBuffer({
        size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC
      }));
      this._readback = _resources.track('gpu-buffer', device.createBuffer({
        size: count * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
      }));
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  writes(jobIndex: number): GPUComputePassTimestampWrites | undefined {
    const mark = this._indices.get(jobIndex);
    if (!mark) return undefined;
    const index = mark.index % MAX_QUERY_SET_COUNT;
    return {
      querySet: this._queries[Math.floor(mark.index / MAX_QUERY_SET_COUNT)],
      beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1
    };
  }

  resolve(encoder: GPUCommandEncoder) {
    // Each set's results start at a multiple of 4096 × 8 bytes, which meets the 256-byte offset alignment.
    for (const [set, queries] of this._queries.entries()) {
      encoder.resolveQuerySet(queries, 0, queries.count, this._resolve, set * MAX_QUERY_SET_COUNT * 8);
    }
    encoder.copyBufferToBuffer(this._resolve, 0, this._readback, 0, this._readback.size);
  }

  async read(): Promise<NativeUNetExecutionProfile> {
    await this._readback.mapAsync(GPUMapMode.READ);
    const timestamps = new BigUint64Array(this._readback.getMappedRange());
    const times = new Map<string, number>();
    for (const { index, id } of this._indices.values()) {
      const duration = Number(timestamps[index + 1] - timestamps[index]) / 1e6;
      times.set(id, (times.get(id) ?? 0) + duration);
    }
    const layers = [...times].map(([id, durationMs]) => ({ id, durationMs }));
    return { totalMs: layers.reduce((sum, layer) => sum + layer.durationMs, 0), layers };
  }

  /** Also releases what a constructor that threw had created. */
  dispose() {
    const { _resolve: resolve, _readback: readback } = this;
    if (readback?.mapState === 'mapped') readback.unmap();
    for (const queries of this._queries) this._resources.release('gpu-query-set', queries, () => queries.destroy());
    if (resolve) this._resources.release('gpu-buffer', resolve, () => resolve.destroy());
    if (readback) this._resources.release('gpu-buffer', readback, () => readback.destroy());
  }
}

export class LayeredExecution {
  private readonly _jobs: {
    spec: JobSpec;
    pipeline: GPUComputePipeline;
    alphaPipeline?: GPUComputePipeline;
    inputs: GPUBindGroupEntry[];
    group?: GPUBindGroup;
  }[];
  private readonly _arena: GPUBuffer;
  private readonly _params: GPUBuffer;
  private readonly _pacing = new LayeredPacing();
  private readonly _work: { stage: number; work: number }[];
  private _lastBindings?: readonly GPUBuffer[];
  private _lastAlpha = false;
  private _inputScale = 1;
  private _disposed = false;

  static describe(
    plan: LayeredPlan,
    width: number,
    height: number,
    hdr: boolean,
    transfer: HDRTransfer,
    kernel: (node: ExecutableModelNode, shape: ModelValueShape) => NodePipeline,
    layoutKernel: (node: ExecutableModelNode, layout: KernelLayout) => NativePipelineSpec
  ) {
    const sourceCount = plan.image.inputShape.channels / 3;
    // Both conversion variants compile with the workspace, so RGB and alpha
    // runs of one size share it without compiling on the first alpha frame.
    const pack = { key: `rows/pack/${sourceCount}/${hdr}/${transfer}`, code: createPackedInputShader('fp16', sourceCount, hdr, transfer) };
    const packAlpha = { key: `${pack.key}/alpha`, code: createPackedInputShader('fp16', sourceCount, hdr, transfer, true) };
    const output = { key: `rows/output/${hdr}/${transfer}`, code: createLayeredOutputShader(hdr, transfer) };
    const outputAlpha = { key: `${output.key}/alpha`, code: createLayeredOutputShader(hdr, transfer, true) };
    const nodeCache = new Map<string, NodePipeline>();
    const layoutCache = new Map<string, NativePipelineSpec>();
    const layoutSpec = (node: ExecutableModelNode, base: NodePipeline, layout: KernelLayout) => {
      const key = `${layoutKey(layout)}${base.spec.key}`;
      let spec = layoutCache.get(key);
      if (!spec) {
        spec = layoutKernel(node, layout);
        layoutCache.set(key, spec);
      }
      return spec;
    };
    const specs: JobSpec[] = [];
    for (const job of plan.jobs) {
      const { rows: { start, end } } = job;
      const networkWidth = plan.image.inputShape.width;
      const { inputX, outputX, outputWidth } = plan.columns[job.column];
      if (job.kind === 'pack') {
        specs.push({ job, pipeline: pack, alpha: packAlpha, groups: groups2D(networkWidth, end - start),
          params: [width, height, networkWidth, end - start, inputX, start, 0], scaleWord: 6 });
        continue;
      }
      if (job.kind === 'output') {
        specs.push({ job, pipeline: output, alpha: outputAlpha, groups: groups2D(outputWidth, end - start),
          params: [width, networkWidth, start, end - start, job.inputs[0].origin, 0, outputX, inputX, outputWidth],
          scaleWord: 5 });
        continue;
      }
      const { node, outputShape } = job.node!;
      let base = nodeCache.get(node.id);
      if (!base) {
        base = kernel(node, outputShape);
        nodeCache.set(node.id, base);
      }
      const [first, second] = layerInputs(node).map((id) => plan.image.valueShapes.get(id)!);
      let baseParams: number[];
      if (second) {
        baseParams = [outputShape.width, outputShape.height, blocks(outputShape), blocks(first) + blocks(second),
          first.width, first.height, second.width, second.height];
      } else {
        baseParams = [first.width, first.height, outputShape.width, outputShape.height];
        if (node.op !== 'maxPool2d' && !base.spec.quad) baseParams.push(blocks(first));
        if (!base.spec.quad) baseParams.push(blocks(outputShape));
      }
      if (spansEntireLayer(job, outputShape.height)) {
        specs.push({ job, pipeline: layoutSpec(node, base, ARENA_LAYOUT), groups: base.dispatch, params: baseParams, node: base });
        continue;
      }
      const rows = layoutSpec(node, base, rowLayout(job));
      specs.push({ job, pipeline: rows, groups: rowGroups(rows.rowTile!, base.dispatch, job, outputShape),
        params: [start, end, job.inputs[0].origin, job.inputs[1]?.origin ?? 0, job.output!.origin,
          job.inputs[0].ring, job.inputs[1]?.ring ?? 0, job.output!.ring, ...baseParams], node: base });
    }
    return specs;
  }

  static uniformStride(limits: GPUSupportedLimits) {
    return Math.ceil(64 / limits.minUniformBufferOffsetAlignment) * limits.minUniformBufferOffsetAlignment;
  }

  constructor(
    private readonly _device: GPUDevice,
    private readonly _resources: OIDNResourceTracker,
    readonly plan: LayeredPlan,
    readonly width: number,
    readonly height: number,
    readonly output: GPUBuffer,
    jobs: JobSpec[],
    pipelines: Map<string, GPUComputePipeline>
  ) {
    this._work = plan.jobs.map((job) => ({ stage: job.stage, work: layeredWork(plan, job) }));
    this._arena = _resources.track('gpu-buffer',
      _device.createBuffer({ label: 'oidn/rows/activations', size: plan.arenaBytes, usage: GPUBufferUsage.STORAGE }));
    const stride = LayeredExecution.uniformStride(_device.limits);
    let params: GPUBuffer | undefined;
    try {
      this._params = params = _resources.track('gpu-buffer', _device.createBuffer({
        label: 'oidn/rows/params', size: stride * jobs.length,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, mappedAtCreation: true
      }));
      const mapped = params.getMappedRange();
      const data = new Uint32Array(mapped);
      const floats = new Float32Array(mapped);
      for (const [index, job] of jobs.entries()) {
        data.set(job.params, index * stride / 4);
        if (job.scaleWord !== undefined) floats[index * stride / 4 + job.scaleWord] = this._inputScale;
      }
      params.unmap();

      this._jobs = jobs.map((spec, index) => {
        const { job } = spec;
        const buffers = job.inputs.map(({ surface }) => this._binding(surface));
        if (spec.node?.weights && spec.node.bias) {
          buffers.push({ buffer: spec.node.weights }, { buffer: spec.node.bias });
        }
        if (job.output) buffers.push(this._binding(job.output.surface));
        buffers.push({ buffer: this._params, offset: index * stride,
          size: Math.ceil(spec.params.length / 4) * 16 });
        const pipeline = pipelines.get(spec.pipeline.key)!;
        const alphaPipeline = spec.alpha && pipelines.get(spec.alpha.key);
        const inputs = buffers.map((resource, binding) => ({ resource, binding }));
        const group = job.kind === 'network' ? this._bindings(pipeline, inputs) : undefined;
        return { spec, pipeline, alphaPipeline, inputs, group };
      });
    } catch (error) {
      _resources.release('gpu-buffer', params, () => params!.destroy());
      _resources.release('gpu-buffer', this._arena, () => this._arena.destroy());
      throw error;
    }
  }

  private _binding(surface: string): GPUBufferBinding {
    return { buffer: this._arena, ...this.plan.surfaces.get(surface)! };
  }

  private _bindings(pipeline: GPUComputePipeline, entries: GPUBindGroupEntry[]) {
    return this._device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  }

  createProfile() {
    return new LayeredProfile(this._device, this._resources, this.plan.jobs);
  }

  /** HDR color scale of the conversion jobs; 1 for LDR. */
  setInputScale(scale: number) {
    if (scale === this._inputScale) return;
    this._inputScale = scale;
    const stride = LayeredExecution.uniformStride(this._device.limits);
    const value = new Float32Array([scale]);
    for (const [index, { spec }] of this._jobs.entries()) {
      if (spec.scaleWord !== undefined) this._device.queue.writeBuffer(this._params, index * stride + spec.scaleWord * 4, value);
    }
  }

  nextBatch(first: number, targetMs: number) {
    return this._pacing.next(this._work, first, targetMs);
  }

  observeBatch(batch: ReturnType<LayeredPacing['next']>, durationMs: number) {
    this._pacing.observe(batch, durationMs);
  }

  /** Pipeline of a job; conversion jobs pick the alpha variant for alpha runs. */
  private _pipeline(job: LayeredExecution['_jobs'][number], alpha: boolean) {
    return alpha ? job.alphaPipeline ?? job.pipeline : job.pipeline;
  }

  submit(
    inputs: readonly GPUBuffer[],
    first: number,
    end: number,
    copyInput: boolean,
    alpha: boolean,
    profile?: LayeredProfile
  ) {
    if (this._disposed) throw new Error('Layered OIDN workspace is disposed');
    if (!this._lastBindings || alpha !== this._lastAlpha ||
        inputs.some((buffer, index) => this._lastBindings![index] !== buffer)) {
      for (const job of this._jobs) {
        if (job.spec.job.kind === 'network') continue;
        const resources = job.spec.job.kind === 'pack'
          ? [...inputs.map((buffer) => ({ buffer })), ...job.inputs.map(({ resource }) => resource)]
          : [job.inputs[0].resource, { buffer: inputs[0] }, { buffer: this.output }, job.inputs[1].resource];
        job.group = this._bindings(this._pipeline(job, alpha), resources.map((resource, binding) => ({ resource, binding })));
      }
      this._lastBindings = [...inputs];
      this._lastAlpha = alpha;
    }

    const encoder = this._device.createCommandEncoder({ label: 'oidn/rows' });
    if (copyInput) encoder.copyBufferToBuffer(inputs[0], 0, this.output, 0, this.width * this.height * 16);
    for (let index = first; index < end; index++) {
      const job = this._jobs[index];
      const { spec, group } = job;
      const pipeline = this._pipeline(job, alpha);
      const label = spec.job.node?.node.id ?? spec.job.kind;
      const pass = encoder.beginComputePass({ label: `oidn/rows/${label}`, timestampWrites: profile?.writes(index) });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group!);
      pass.dispatchWorkgroups(...spec.groups);
      pass.end();
    }
    if (end === this._jobs.length) profile?.resolve(encoder);
    this._device.queue.submit([encoder.finish()]);
  }

  /** Bytes of the buffers this workspace owns. */
  get bytes() {
    return this._params.size + this._arena.size + this.output.size;
  }

  dispose() {
    this._disposed = true;
    for (const buffer of [this._params, this._arena, this.output]) {
      this._resources.release('gpu-buffer', buffer, () => buffer.destroy());
    }
    this._lastBindings = undefined;
  }
}
