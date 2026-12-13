import { planModelExecution, type GraphOptimizationOptions } from './graphOptimizer.js';
import type { UNetModelGraph } from './modelSpec.js';
import { layeredMinimumArena } from './layeredPlan.js';
import { OIDN_TILE_ALIGNMENT, planColumnWindows, tileOverlap } from './tileScheduler.js';

/** Column windows of a strip layout and the network plan of one window. */
export interface LayeredWindows {
  image: ReturnType<typeof planModelExecution>;
  windows: ReturnType<typeof planColumnWindows>['windows'];
  overlap: number;
}

// Keep the fewest columns that can hold the saved features, then narrower
// alternatives if the full workspace or a binding exceeds a device limit.
export function layeredWindows(
  model: UNetModelGraph, options: GraphOptimizationOptions, width: number, height: number,
  alignment: number, maxColumns: number, arenaLimit: number, minColumns = 1
) {
  const overlap = tileOverlap(model.spec.receptiveField);
  const candidates: LayeredWindows[] = [];
  let narrowest = Infinity;
  for (let count = minColumns; count <= maxColumns; count++) {
    const columns = planColumnWindows(width, count, overlap);
    // Alignment can widen a window over fewer columns; a later count may still be narrower.
    if (columns.inputWidth >= narrowest) continue;
    narrowest = columns.inputWidth;
    const image = planModelExecution(
      model, columns.inputWidth, Math.ceil(height / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT, options
    );
    const minimum = layeredMinimumArena(image, alignment);
    if (minimum === undefined) break;
    if (minimum <= arenaLimit) {
      candidates.push({ image, windows: columns.windows, overlap: columns.overlap });
    }
  }
  return candidates;
}
