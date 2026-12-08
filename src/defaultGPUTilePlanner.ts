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

interface TileCandidate {
  plan: TilePlan;
  largestPixels: number;
  bytes: number;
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
  private _tileTimePerPixel?: number;
  private _recentRates: number[] = [];
  private _active?: TileCandidate;
  private _candidates?: TileCandidate[];
  private _allocationPixelLimit = Infinity;
  private _ranWholeTile = false;

  constructor(readonly width: number, readonly height: number) {}

  get hasWarmTimings() {
    return this._recentRates.length >= 2;
  }

  observe(plan: TilePlan, tileTimesMs: readonly number[], newWorkspace = false) {
    if (plan.tiles.length === 1) this._ranWholeTile = true;
    const active = this._candidates?.find((candidate) => candidate.plan === plan);
    if (active !== this._active || newWorkspace) {
      this._active = active;
      this._recentRates.length = 0;
    }
    if (newWorkspace) {
      this._tileTimePerPixel = undefined;
      return;
    }
    const first = tileTimesMs.length >= 3 ? 1 : 0;
    const rates = tileTimesMs.slice(first).map((duration, index) => {
      const { input } = plan.tiles[first + index];
      return duration / (input.width * input.height);
    }).filter((rate) => Number.isFinite(rate) && rate > 0).sort((a, b) => a - b);
    if (!rates.length) return;
    const rate = rates[Math.ceil(rates.length * 0.75) - 1];
    this._recentRates.push(rate);
    if (this._recentRates.length > 3) this._recentRates.shift();
    this._tileTimePerPixel = this._tileTimePerPixel === undefined
      ? rate : this._tileTimePerPixel * 0.65 + rate * 0.35;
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
    footprint: (width: number, height: number) => TileFootprint | undefined,
    checkWholeTile = false
  ) {
    const rate = this._tileTimePerPixel;
    if (fallback.tiles.length <= 1) return undefined;
    const { _recentRates: recentRates, _active: active } = this;
    const isUsable = ({ plan, largestPixels }: TileCandidate) =>
      largestPixels <= this._allocationPixelLimit && plan.tiles.length < fallback.tiles.length &&
      plan.inputPixelCount < fallback.inputPixelCount;
    const keepActive = active && isUsable(active);
    if (rate === undefined || !this.hasWarmTimings) return keepActive ? active.plan : undefined;
    const candidates = this._candidates ??=
      this._buildCandidates(fallback.overlap, initialEdge, limits, weightBytes, footprint);
    const promotionRate = Math.max(rate, ...recentRates.slice(-2));
    const next = candidates.find((candidate) => {
      // Before choosing strips, let a plausible whole tile run once. Its
      // own warm timings can confirm whether it actually meets the target.
      const checkingWhole = checkWholeTile && !this._ranWholeTile && candidate.plan.tiles.length === 1;
      return isUsable(candidate) &&
        candidate.largestPixels * promotionRate * (checkingWhole ? 1 : TIME_HEADROOM) <= targetTileTimeMs;
    });
    // Only growth requires headroom. Keep a working layout through brief
    // queue delays, and shrink after sustained evidence it exceeds the target.
    if (keepActive &&
        (recentRates.length < 3 || rate * active.largestPixels <= targetTileTimeMs ||
          recentRates.some((sample) => sample * active.largestPixels <= targetTileTimeMs))) {
      return next && candidates.indexOf(next) < candidates.indexOf(active)
        ? next.plan : active.plan;
    }
    return next?.plan;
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
    const candidates: TileCandidate[] = [];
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
