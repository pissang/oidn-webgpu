import { BufferUsage } from '../gpuTypes.js';
import { WORKGROUP_SIZE } from '../kernels/common.js';
import { createUniformBuffer } from '../kernels/weights.js';
import type { LayeredDispatch } from '../layeredNetwork.js';
import {
  LAYERED_BANDS, LAYERED_MAX_COLUMNS, LAYERED_MIN_PREFERRED_BAND,
  LAYERED_PARAM_ALLOWANCE, LAYERED_UNIFORM_BYTES, planLayeredImage, type LayeredPlan
} from '../layeredPlan.js';
import { layeredWindows } from '../layeredWindows.js';
import { NativeUNetCore } from '../nativeUNetCore.js';
import { tileKernels, type TileKernels } from '../tileFootprint.js';
import { optimizeModelGraph } from '../graphOptimizer.js';
import { dispatch, type Binding, type ImagePasses } from './denoise.js';
import type { RecordingDevice } from './recordingDevice.js';

export interface StripLimits {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  minStorageBufferOffsetAlignment: number;
}

export class RecordingUNet extends NativeUNetCore {
  private _stripNetwork(plan: LayeredPlan, maxGroups: number) {
    const describe = this._layeredNetwork(plan);
    const network: (LayeredDispatch | undefined)[] = [];
    for (const job of plan.jobs) {
      if (job.kind !== 'network') {
        network.push(undefined);
        continue;
      }
      const spec = describe(job);
      if (!spec.pipeline || Math.max(spec.groups[0], spec.groups[1], spec.groups[2]) > maxGroups) return;
      network.push(spec);
    }
    return network;
  }

  private _tileKernelMap?: TileKernels;

  get maxWorkgroups() {
    return this._device.limits.maxComputeWorkgroupsPerDimension;
  }

  /** Buffers of one tile-shaped execution, as `_createExecution` allocates them. */
  tileFootprint(width: number, height: number) {
    this._tileKernelMap ??= tileKernels(optimizeModelGraph(this._model, this._convPoolOptions()),
      (node, isFinal) => this._nodePipelineSpec(node, isFinal));
    return this._tileFootprint(width, height, this._tileKernelMap);
  }

  /**
   * A strip layout whose workspace (arena and one uniform per dispatch) fits
   * `budget` bytes and the device limits; undefined when none does.
   */
  planStrips(width: number, height: number, limits: StripLimits, budget: number) {
    if (this.precision !== 'fp16' || this.kernelSetting === 'direct') return;
    // Native workspaces exclude caller-owned images and shared model weights.
    const arenaLimit = Math.min(limits.maxBufferSize, budget - LAYERED_PARAM_ALLOWANCE);
    const alignment = limits.minStorageBufferOffsetAlignment;
    const maxGroups = this.maxWorkgroups;
    const candidates = layeredWindows(this._model, this._convPoolOptions(), width, height,
      alignment, LAYERED_MAX_COLUMNS, arenaLimit);
    for (const { image, windows, overlap } of candidates) {
      if (image.inputShape.width > maxGroups * WORKGROUP_SIZE) continue;
      for (const band of LAYERED_BANDS) {
        if (band < LAYERED_MIN_PREFERRED_BAND) break;
        const plan = planLayeredImage(image, width, height, band, alignment, windows, overlap);
        if (!plan || plan.arenaBytes > arenaLimit || plan.largestBinding > limits.maxStorageBufferBindingSize) continue;
        if (plan.jobs.some(job => job.kind !== 'network' && job.rows.end - job.rows.start > maxGroups * WORKGROUP_SIZE)) continue;
        // One uniform per job and one for the frame.
        if (plan.arenaBytes + (plan.jobs.length + 1) * LAYERED_UNIFORM_BYTES > budget) continue;
        const network = this._stripNetwork(plan, maxGroups);
        if (network) return { plan, network };
      }
    }
  }

  recordStrips(
    device: RecordingDevice, strips: NonNullable<ReturnType<RecordingUNet['planStrips']>>,
    passes: ImagePasses
  ) {
    const { plan, network } = strips;
    const arena = device.createBuffer({
      label: 'oidn/rows/activations', size: plan.arenaBytes, usage: BufferUsage.STORAGE
    });
    const bind = ({ surface }: { surface: string }): Binding => ({
      buffer: arena, ...plan.surfaces.get(surface)!
    });
    const width = plan.image.inputShape.width;
    for (const [index, job] of plan.jobs.entries()) {
      const { inputX, outputX, outputWidth } = plan.columns[job.column];
      if (job.kind === 'pack') {
        passes.pack(bind(job.output!), inputX, job.rows.start, width, job.rows.end - job.rows.start);
      } else if (job.kind === 'output') {
        const source = job.inputs[0];
        passes.write(bind(source), width, inputX, source.origin,
          outputX, job.rows.start, outputWidth, job.rows.end - job.rows.start);
      } else {
        const { node, pipeline, params, groups } = network[index]!;
        if (pipeline.kernel) this.usedKernels.add(pipeline.kernel);
        const resources = job.inputs.map(bind);
        if (node.weights && node.bias) resources.push({ buffer: node.weights }, { buffer: node.bias });
        resources.push(bind(job.output!), { buffer: createUniformBuffer(device, 'oidn/rows/params', params) });
        dispatch(device, this._pipeline(pipeline.key, pipeline.code), resources, groups);
      }
    }
  }
}
