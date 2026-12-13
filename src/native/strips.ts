import { BufferUsage } from '../gpuTypes.js';
import { WORKGROUP_SIZE } from '../kernels/common.js';
import { createUniformBuffer } from '../kernels/weights.js';
import type { LayeredDispatch } from '../layeredNetwork.js';
import {
  LAYERED_BANDS, LAYERED_BUDGET, LAYERED_MAX_COLUMNS, LAYERED_MIN_PREFERRED_BAND,
  LAYERED_PARAM_ALLOWANCE, LAYERED_UNIFORM_BYTES, planLayeredImage, type LayeredPlan
} from '../layeredPlan.js';
import { layeredWindows } from '../layeredWindows.js';
import { NativeUNetCore } from '../nativeUNetCore.js';
import type { TilePlan, TileRect } from '../tileScheduler.js';
import { dispatch, type Binding, type ImagePasses } from './denoise.js';
import type { RecordingDevice } from './recordingDevice.js';

export interface StripLimits {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  minStorageBufferOffsetAlignment: number;
}

// Output tiles remain the caller's logical grid. A strip can cross several
// tile boundaries and a tile can receive rows from adjacent column windows.
function outputPieces(plan: LayeredPlan, grid: TilePlan, heightPixels: number) {
  return plan.jobs.map(({ kind, column, rows }) => {
    if (kind !== 'output') return [];
    const { outputX, outputWidth } = plan.columns[column];
    const pieces: TileRect[] = [];
    const first = Math.floor(rows.start * grid.rows / heightPixels);
    const last = Math.ceil(rows.end * grid.rows / heightPixels);
    for (let index = first * grid.columns; index < last * grid.columns; index++) {
      const tile = grid.tiles[index].output;
      const x = Math.max(tile.x, outputX);
      const y = Math.max(tile.y, rows.start);
      const width = Math.min(tile.x + tile.width, outputX + outputWidth) - x;
      const height = Math.min(tile.y + tile.height, rows.end) - y;
      if (width > 0 && height > 0) pieces.push({ x, y, width, height });
    }
    return pieces;
  });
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

  planStrips(width: number, height: number, grid: TilePlan, limits: StripLimits) {
    if (grid.tiles.length < 2 || this.precision !== 'fp16' || this.kernelSetting === 'direct') return;
    // Native workspaces exclude caller-owned images and shared model weights.
    const arenaLimit = Math.min(limits.maxBufferSize, LAYERED_BUDGET - LAYERED_PARAM_ALLOWANCE);
    const alignment = limits.minStorageBufferOffsetAlignment;
    const maxGroups = this._device.limits.maxComputeWorkgroupsPerDimension;
    const candidates = layeredWindows(this._model, this._convPoolOptions(), width, height,
      alignment, Math.min(grid.columns, LAYERED_MAX_COLUMNS), arenaLimit);
    for (const { image, windows, overlap } of candidates) {
      if (image.inputShape.width > maxGroups * WORKGROUP_SIZE) continue;
      // A narrow window can repeat more context than the original tiles.
      if (image.inputShape.width * image.inputShape.height * windows.length >= grid.inputPixelCount) continue;
      for (const band of LAYERED_BANDS) {
        if (band < LAYERED_MIN_PREFERRED_BAND) break;
        const plan = planLayeredImage(image, width, height, band, alignment, windows, overlap);
        if (!plan || plan.arenaBytes > arenaLimit || plan.largestBinding > limits.maxStorageBufferBindingSize) continue;
        if (plan.jobs.some(job => job.kind !== 'network' && job.rows.end - job.rows.start > maxGroups * WORKGROUP_SIZE)) continue;
        const pieces = outputPieces(plan, grid, height);
        // Reserve one uniform for the frame and one per dispatch, including each output piece.
        const uniforms = pieces.reduce((sum, rects) => sum + Math.max(1, rects.length), 1);
        if (plan.arenaBytes + uniforms * LAYERED_UNIFORM_BYTES > LAYERED_BUDGET) continue;
        const network = this._stripNetwork(plan, maxGroups);
        if (network) return { plan, pieces, network };
      }
    }
  }

  recordStrips(
    device: RecordingDevice, strips: NonNullable<ReturnType<RecordingUNet['planStrips']>>,
    passes: ImagePasses
  ) {
    const { plan, pieces, network } = strips;
    const arena = device.createBuffer({
      label: 'oidn/rows/activations', size: plan.arenaBytes, usage: BufferUsage.STORAGE
    });
    const bind = ({ surface }: { surface: string }): Binding => ({
      buffer: arena, ...plan.surfaces.get(surface)!
    });
    const width = plan.image.inputShape.width;
    for (const [index, job] of plan.jobs.entries()) {
      const { inputX } = plan.columns[job.column];
      if (job.kind === 'pack') {
        passes.pack(bind(job.output!), inputX, job.rows.start, width, job.rows.end - job.rows.start);
      } else if (job.kind === 'output') {
        const source = job.inputs[0];
        for (const rect of pieces[index]) {
          passes.write(bind(source), width, inputX, source.origin, rect.x, rect.y, rect.width, rect.height);
        }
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
