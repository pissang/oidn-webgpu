import { WORKGROUP_SIZE } from './WGPUComputePass.js';
import { OIDN_TILE_ALIGNMENT, planTileGrid, type TilePlan } from './tileScheduler.js';

const BUFFER_BUDGET = 256 * 1024 * 1024;
const CONVERSION_BUFFER_ALLOWANCE = 16 * 1024;
const TIME_HEADROOM = 1.2;

interface TileFootprint {
  bytes: number;
  largestStorageBuffer: number;
  maxWorkgroups: number;
}

export function tileInputShapes(plan: TilePlan) {
  return [...new Map(plan.tiles.map(({ input }) =>
    [`${input.width}x${input.height}`, { width: input.width, height: input.height }]
  )).values()];
}

function largestTile(plan: TilePlan) {
  return Math.max(...tileInputShapes(plan).map(({ width, height }) => width * height));
}

export class DefaultGPUTilePlanner {
  private _samples = 0;
  private _tileTimePerPixel = 0;
  private _candidates?: { plan: TilePlan; largestPixels: number; bytes: number }[];
  private _allocationPixelLimit = Infinity;

  constructor(readonly width: number, readonly height: number) {}

  observe(plan: TilePlan, tileTimesMs: readonly number[]) {
    const first = tileTimesMs.length >= 3 ? 1 : 0;
    const rates = tileTimesMs.slice(first).map((duration, index) => {
      const { input } = plan.tiles[first + index];
      return duration / (input.width * input.height);
    }).filter((rate) => Number.isFinite(rate) && rate > 0).sort((a, b) => a - b);
    if (!rates.length) return;
    const rate = rates[Math.ceil(rates.length * 0.75) - 1];
    this._tileTimePerPixel = this._samples === 0 ? rate : this._tileTimePerPixel * 0.65 + rate * 0.35;
    this._samples++;
  }

  rejectAllocation(plan: TilePlan) {
    this._allocationPixelLimit = Math.min(this._allocationPixelLimit, largestTile(plan) - 1);
  }

  select(
    fallback: TilePlan,
    initialEdge: number,
    targetTileTimeMs: number,
    limits: Pick<GPUSupportedLimits, 'maxBufferSize' | 'maxStorageBufferBindingSize' | 'maxComputeWorkgroupsPerDimension'>,
    weightBytes: number,
    footprint: (width: number, height: number) => TileFootprint | undefined
  ) {
    if (this._samples < 2 || fallback.tiles.length <= 1) return undefined;
    this._candidates ??= this._buildCandidates(fallback.overlap, initialEdge, limits, weightBytes, footprint);
    const maxPixels = Math.min(this._allocationPixelLimit,
      targetTileTimeMs / (this._tileTimePerPixel * TIME_HEADROOM));
    return this._candidates.find(({ plan, largestPixels }) =>
      largestPixels <= maxPixels && plan.tiles.length < fallback.tiles.length &&
      plan.inputPixelCount < fallback.inputPixelCount
    )?.plan;
  }

  private _buildCandidates(
    overlap: number,
    initialEdge: number,
    limits: Pick<GPUSupportedLimits, 'maxBufferSize' | 'maxStorageBufferBindingSize' | 'maxComputeWorkgroupsPerDimension'>,
    weightBytes: number,
    footprint: (width: number, height: number) => TileFootprint | undefined
  ) {
    const { width, height } = this;
    const bufferLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
    const dispatchLimit = limits.maxComputeWorkgroupsPerDimension;
    const outputBytes = Math.max(80, width * height * 16);
    const fixedBytes = outputBytes + weightBytes + CONVERSION_BUFFER_ALLOWANCE;
    const candidates: { plan: TilePlan; largestPixels: number; bytes: number }[] = [];
    if (outputBytes > bufferLimit || fixedBytes >= BUFFER_BUDGET) return candidates;

    const align = (edge: number) => Math.ceil(edge / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT;
    const footprints = new Map<string, TileFootprint | undefined>();
    let edge = align(Math.max(width, height));
    while (edge > initialEdge) {
      const plan = planTileGrid(width, height, edge, overlap);
      // All edges down to this value produce the same balanced grid.
      const smallestEdge = align(Math.max(width / plan.columns, height / plan.rows));
      edge = smallestEdge - OIDN_TILE_ALIGNMENT;
      if (Math.ceil(Math.max(plan.maxOutputWidth, plan.maxOutputHeight) / WORKGROUP_SIZE) > dispatchLimit) continue;
      let bytes = fixedBytes;
      let fits = true;
      for (const shape of tileInputShapes(plan)) {
        const key = `${shape.width}x${shape.height}`;
        if (!footprints.has(key)) footprints.set(key, footprint(shape.width, shape.height));
        const shapeFootprint = footprints.get(key);
        if (!shapeFootprint || shapeFootprint.largestStorageBuffer > bufferLimit ||
            shapeFootprint.maxWorkgroups > dispatchLimit ||
            Math.ceil(Math.max(shape.width, shape.height) / WORKGROUP_SIZE) > dispatchLimit) {
          fits = false;
          break;
        }
        bytes += shapeFootprint.bytes;
      }
      if (fits && bytes <= BUFFER_BUDGET) candidates.push({ plan, largestPixels: largestTile(plan), bytes });
    }
    return candidates.sort((a, b) => a.plan.inputPixelCount - b.plan.inputPixelCount ||
      a.plan.tiles.length - b.plan.tiles.length || a.bytes - b.bytes);
  }
}
