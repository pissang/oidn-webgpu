import { LAYERED_BUDGET } from '../layeredPlan.js';
import { OIDN_TILE_ALIGNMENT, planTileGrid, type TilePlan } from '../tileScheduler.js';
import type { TileFootprint } from '../tileFootprint.js';
import type { RecordingUNet, StripLimits } from './strips.js';

/**
 * How a native denoise splits the image, resolved from the config at the
 * planner boundary.
 * - `grid`: rectangular tiles of a fixed output edge (config version 1 and
 *   the deprecated `max_tile_size`); 0 runs the whole image.
 * - `auto`: the whole image when it fits, then row strips, then the largest
 *   rectangular tiles that fit. `maxMemoryBytes` bounds the workspace; 0
 *   leaves only the device limits.
 */
export type NativeTiling =
  | { kind: 'grid'; maxTileSize: number }
  | { kind: 'auto'; limits: StripLimits; maxMemoryBytes: number };

export type NativeRoute =
  | { route: 'whole' | 'tiles'; grid: TilePlan }
  | { route: 'strips'; strips: NonNullable<ReturnType<RecordingUNet['planStrips']>> };

/** The frame uniform, then per tile the input (8 words) and output (12 words) uniforms. */
const FRAME_BYTES = 16;
const TILE_UNIFORM_BYTES = 32 + 48;

const alignUp = (value: number) => Math.ceil(value / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT;

export function selectNativeRoute(
  executor: RecordingUNet, width: number, height: number, overlap: number, tiling: NativeTiling
): NativeRoute {
  const longest = Math.max(width, height);
  if (tiling.kind === 'grid') {
    const grid = planTileGrid(width, height, tiling.maxTileSize || alignUp(longest), overlap);
    return { route: grid.tiles.length === 1 ? 'whole' : 'tiles', grid };
  }
  const { limits } = tiling;
  const budget = tiling.maxMemoryBytes || Infinity;
  const footprints = new Map<string, TileFootprint | undefined>();
  const footprint = (w: number, h: number) => {
    const key = `${w}x${h}`;
    if (!footprints.has(key)) footprints.set(key, executor.tileFootprint(w, h));
    return footprints.get(key);
  };
  const fits = (edge: number) => {
    const grid = planTileGrid(width, height, edge, overlap);
    let bytes = FRAME_BYTES + grid.tiles.length * TILE_UNIFORM_BYTES;
    const shapes = new Map(grid.tiles.map(({ input }) => [`${input.width}x${input.height}`, input]));
    for (const { width: w, height: h } of shapes.values()) {
      const shape = footprint(w, h);
      if (!shape || shape.maxWorkgroups > executor.maxWorkgroups ||
          shape.largestStorageBuffer > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)) return;
      bytes += shape.bytes;
    }
    return bytes <= budget ? grid : undefined;
  };
  const wholeEdge = alignUp(longest);
  const whole = fits(wholeEdge);
  if (whole) return { route: 'whole', grid: whole };
  const strips = executor.planStrips(width, height, limits, Math.min(budget, LAYERED_BUDGET));
  if (strips) return { route: 'strips', strips };
  // Fewest tiles first: every tile count along the longer side gives one edge.
  for (let count = 2, previous = wholeEdge; previous > OIDN_TILE_ALIGNMENT; count++) {
    const edge = Math.max(OIDN_TILE_ALIGNMENT, alignUp(Math.ceil(longest / count)));
    if (edge >= previous) continue;
    previous = edge;
    const grid = fits(edge);
    if (grid) return { route: 'tiles', grid };
  }
  throw new Error(tiling.maxMemoryBytes
    ? `No native tiling fits max_memory_mb (${tiling.maxMemoryBytes / 1048576} MiB) and the device limits`
    : 'No native tiling fits the device limits');
}
