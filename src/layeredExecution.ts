import type { ExecutableModelNode, ModelValueShape } from './graphOptimizer.js';
import { layerInputs, type LayeredJob, type LayeredPlan } from './layeredPlan.js';
import { arenaKernel, createRowKernel, type RowKernel } from './layeredShaders.js';
import type { NativePipelineSpec } from './nativeUNetCore.js';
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
  groups: Dispatch;
  params: number[];
  node?: NodePipeline;
}

const blocks = (shape: ModelValueShape) => Math.ceil(shape.channels / 4);
const groups2D = (width: number, height: number): Dispatch => [Math.ceil(width / 8), Math.ceil(height / 8), 1];

function rowGroups(kernel: RowKernel, base: Dispatch, job: LayeredJob, shape: ModelValueShape): Dispatch {
  const { start, end } = job.rows;
  const height = end - start;
  switch (kernel.kind) {
    case 'gemm': return [Math.ceil(shape.width * height / kernel.width), base[1], base[2]];
    case 'subpixel': {
      const pairs = Math.ceil(end / 2) - Math.floor(start / 2);
      return [Math.ceil(Math.ceil(shape.width / 2) * pairs / kernel.width), base[1], base[2]];
    }
    case 'quad-decoder':
    case 'quad': return [base[0], Math.ceil((height + start % 2) / kernel.height), 1];
    case 'quad-pool': return [base[0], Math.ceil(height * 2 / kernel.height), 1];
    case 'pool':
    case 'rgb': return [base[0], Math.ceil(height / 8), base[2]];
  }
}

export class LayeredExecution {
  private readonly _jobs: { spec: JobSpec; pipeline: GPUComputePipeline; inputs: GPUBindGroupEntry[]; group?: GPUBindGroup }[];
  private readonly _arena: GPUBuffer;
  private readonly _params: GPUBuffer;
  private _lastBindings?: readonly GPUBuffer[];

  static describe(
    plan: LayeredPlan,
    width: number,
    height: number,
    hdr: boolean,
    transfer: HDRTransfer,
    kernel: (node: ExecutableModelNode, shape: ModelValueShape) => NodePipeline
  ) {
    const sourceCount = plan.image.inputShape.channels / 3;
    const pack = { key: `rows/pack/${sourceCount}/${hdr}/${transfer}`, code: createPackedInputShader('fp16', sourceCount, hdr, transfer) };
    const output = { key: `rows/output/${hdr}/${transfer}`, code: createLayeredOutputShader(hdr, transfer) };
    const nodeCache = new Map<string, NodePipeline>();
    const rowCache = new Map<string, RowKernel>();
    const specs: JobSpec[] = [];
    for (const job of plan.jobs) {
      const { rows: { start, end } } = job;
      const networkWidth = plan.image.inputShape.width;
      if (job.kind === 'pack') {
        specs.push({ job, pipeline: pack, groups: groups2D(networkWidth, end - start),
          params: [width, height, networkWidth, end - start, 0, start] });
        continue;
      }
      if (job.kind === 'output') {
        specs.push({ job, pipeline: output, groups: groups2D(width, end - start),
          params: [width, networkWidth, start, end - start, job.inputs[0].origin] });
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
      const spanEntireLayer = start === 0 && end === outputShape.height && job.inputs.every(({ origin, ring }) => !origin && !ring) &&
        job.output!.origin === 0 && job.output!.ring === 0;
      if (spanEntireLayer) {
        specs.push({ job, pipeline: arenaKernel(base.spec), groups: base.dispatch, params: baseParams, node: base });
        continue;
      }
      const mode = ({ origin, ring }: { origin: number; ring: number }) => ring ? 'ring' : origin ? 'window' : 'image';
      const addresses = job.inputs.map(mode);
      const result = mode(job.output!);
      const rowKey = `${base.spec.key}/${addresses.join('+')}/${result}`;
      let rows = rowCache.get(rowKey);
      if (!rows) {
        rows = createRowKernel(node, base.spec, addresses, result);
        rows.spec = arenaKernel(rows.spec);
        rowCache.set(rowKey, rows);
      }
      specs.push({ job, pipeline: rows.spec, groups: rowGroups(rows, base.dispatch, job, outputShape),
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
    this._arena = _resources.track('gpu-buffer',
      _device.createBuffer({ label: 'oidn/rows/activations', size: plan.arenaBytes, usage: GPUBufferUsage.STORAGE }));
    const stride = LayeredExecution.uniformStride(_device.limits);
    let params: GPUBuffer | undefined;
    try {
      this._params = params = _resources.track('gpu-buffer', _device.createBuffer({
        label: 'oidn/rows/params', size: stride * jobs.length, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true
      }));
      const data = new Uint32Array(params.getMappedRange());
      for (const [index, job] of jobs.entries()) data.set(job.params, index * stride / 4);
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
        const inputs = buffers.map((resource, binding) => ({ resource, binding }));
        const group = job.kind === 'network' ? this._bindings(pipeline, inputs) : undefined;
        return { spec, pipeline, inputs, group };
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

  /** Encodes the layered graph into one queue submission. */
  submit(inputs: readonly GPUBuffer[]) {
    if (!this._lastBindings || inputs.some((buffer, index) => this._lastBindings![index] !== buffer)) {
      for (const job of this._jobs) {
        if (job.spec.job.kind === 'network') continue;
        const resources = job.spec.job.kind === 'pack'
          ? [...inputs.map((buffer) => ({ buffer })), ...job.inputs.map(({ resource }) => resource)]
          : [job.inputs[0].resource, { buffer: inputs[0] }, { buffer: this.output }, job.inputs[1].resource];
        job.group = this._bindings(job.pipeline, resources.map((resource, binding) => ({ resource, binding })));
      }
      this._lastBindings = [...inputs];
    }

    const encoder = this._device.createCommandEncoder({ label: 'oidn/rows' });
    for (const { spec, pipeline, group } of this._jobs) {
      const label = spec.job.node?.node.id ?? spec.job.kind;
      const pass = encoder.beginComputePass({ label: `oidn/rows/${label}` });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group!);
      pass.dispatchWorkgroups(...spec.groups);
      pass.end();
    }
    this._device.queue.submit([encoder.finish()]);
  }

  dispose() {
    for (const buffer of [this._params, this._arena, this.output]) {
      this._resources.release('gpu-buffer', buffer, () => buffer.destroy());
    }
    this._lastBindings = undefined;
  }
}
