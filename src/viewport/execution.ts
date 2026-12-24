import {
  BufferUsage, type OIDNGPUBindGroup, type OIDNGPUBuffer, type OIDNGPUCommandEncoder,
  type OIDNGPUComputePassEncoder, type OIDNGPUComputePipeline, type OIDNGPUDevice
} from '../gpuTypes.js';
import { createMappedBuffer, createUniformBuffer } from '../kernels/weights.js';
import { OIDNResourceTracker } from '../resourceTracker.js';
import type { ViewportPlan } from './plan.js';

export interface ViewportBinding {
  buffer: OIDNGPUBuffer;
  offset?: number;
  size?: number;
}

interface Dispatch {
  pipeline: OIDNGPUComputePipeline;
  group: OIDNGPUBindGroup;
  x: number;
  y: number;
}

export class ViewportWorkspace {
  readonly buffers = new Map<string, ViewportBinding>();
  private owned = new Set<OIDNGPUBuffer>();
  readonly plan: Pick<ViewportPlan, 'jobs' | 'memory' | 'regions' | 'grid'>;
  private pipelines = new Map<number, OIDNGPUComputePipeline>();

  constructor(
    private device: OIDNGPUDevice,
    plan: ViewportPlan,
    private tracker: OIDNResourceTracker,
    weights: Map<string, ViewportBinding>,
    shaderCache = new Map<string, OIDNGPUComputePipeline>()
  ) {
    this.plan = { jobs: plan.jobs, memory: plan.memory, regions: plan.regions, grid: plan.grid };
    try {
      for (const item of plan.persistent) {
        if (item.data) {
          let binding = weights.get(item.name);
          if (!binding) {
            const buffer = createMappedBuffer(device, 'viewport/' + item.name, item.data, BufferUsage.STORAGE);
            binding = { buffer: tracker.track('gpu-buffer', buffer) };
            weights.set(item.name, binding);
          }
          this.buffers.set(item.name, binding);
        } else {
          const buffer = this.allocate(item.name, item.bytes,
            item.name === 'frame' ? BufferUsage.STORAGE | BufferUsage.COPY_DST : BufferUsage.STORAGE);
          this.buffers.set(item.name, { buffer });
        }
      }
      for (const { name, values } of plan.uniforms) {
        const buffer = createUniformBuffer(device, 'viewport/' + name, values);
        this.owned.add(this.tracker.track('gpu-buffer', buffer));
        this.buffers.set(name, { buffer });
      }
      plan.slots.forEach((slot, index) => {
        const buffer = this.allocate('scratch/' + index, slot.capacity, BufferUsage.STORAGE);
        for (const value of slot.values) this.buffers.set(value, { buffer });
      });
      plan.jobs.forEach((job, index) => {
        let pipeline = shaderCache.get(job.code);
        if (!pipeline) {
          const label = 'viewport/' + job.label;
          const module = device.createShaderModule({ label, code: job.code });
          pipeline = device.createComputePipeline({ label, layout: 'auto', compute: { module, entryPoint: 'main' } });
          shaderCache.set(job.code, pipeline);
        }
        this.pipelines.set(index, pipeline);
      });
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  private allocate(name: string, bytes: number, usage: number) {
    const buffer = this.device.createBuffer({ label: 'viewport/' + name, size: bytes, usage });
    this.owned.add(this.tracker.track('gpu-buffer', buffer));
    return buffer;
  }

  bind(external: ReadonlyMap<string, ViewportBinding>, parity: number): Dispatch[] {
    const bufferFor = (name: string) => {
      if (parity !== 0) {
        if (name.startsWith('previous')) name = 'next' + name.slice(8);
        else if (name.startsWith('next')) name = 'previous' + name.slice(4);
      }
      return external.get(name) ?? this.buffers.get(name);
    };
    return this.plan.jobs.map((job, index) => {
      const pipeline = this.pipelines.get(index)!;
      const entries = job.bindings.map(({ value }, binding) => {
        const resource = bufferFor(value);
        if (!resource) throw new Error(`Missing Viewport binding ${value}`);
        return { binding, resource };
      });
      const group = this.device.createBindGroup({
        label: 'viewport/' + job.label, layout: pipeline.getBindGroupLayout(0), entries
      });
      return { pipeline, group, x: job.groupX, y: job.groupY };
    });
  }

  dispose() {
    for (const buffer of this.owned) this.tracker.release('gpu-buffer', buffer, () => buffer.destroy());
    this.owned.clear();
    this.buffers.clear();
    this.pipelines.clear();
    this.plan.jobs = [];
  }
}

export function encodeViewportRange(
  encoder: OIDNGPUCommandEncoder,
  dispatches: readonly Dispatch[],
  first: number,
  end: number
) {
  const pass = encoder.beginComputePass({ label: 'viewport/frame' });
  encodeViewportPass(pass, dispatches, first, end);
  pass.end();
}

export function encodeViewportPass(
  pass: OIDNGPUComputePassEncoder, dispatches: readonly Dispatch[], first: number, end: number
) {
  for (let i = first; i < end; ++i) {
    const command = dispatches[i];
    pass.setPipeline(command.pipeline);
    pass.setBindGroup(0, command.group);
    pass.dispatchWorkgroups(command.x, command.y);
  }
}
