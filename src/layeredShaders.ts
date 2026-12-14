import type { ModelValueShape } from './graphOptimizer.js';
import type { KernelLayout, RowAddress, RowTile } from './kernels/layout.js';
import type { LayeredJob } from './layeredPlan.js';

type Dispatch = [number, number, number];

/** Whole-layer kernels of a strip layout read their inputs from the activation arena. */
export const ARENA_LAYOUT: KernelLayout = { arena: true };

function rowAddress({ origin, ring }: { origin: number; ring: number }): RowAddress {
  return ring ? 'ring' : origin ? 'window' : 'image';
}

/** True when a network job covers its whole layer in image addressing. */
export function spansEntireLayer(job: LayeredJob, outputHeight: number) {
  const { start, end } = job.rows;
  return start === 0 && end === outputHeight && job.inputs.every(({ origin, ring }) => !origin && !ring) &&
    job.output!.origin === 0 && job.output!.ring === 0;
}

/** Arena layout with the row addressing of each input and the output of a network job. */
export function rowLayout(job: LayeredJob): KernelLayout {
  return { arena: true, rows: { inputs: job.inputs.map(rowAddress), output: rowAddress(job.output!) } };
}

/** Workgroups of a row kernel for the rows of one job. */
export function rowGroups(tile: RowTile, base: Dispatch, job: LayeredJob, shape: ModelValueShape): Dispatch {
  const { start, end } = job.rows;
  const height = end - start;
  switch (tile.kind) {
    case 'gemm': return [Math.ceil(shape.width * height / tile.width), base[1], base[2]];
    case 'subpixel': {
      const pairs = Math.ceil(end / 2) - Math.floor(start / 2);
      return [Math.ceil(Math.ceil(shape.width / 2) * pairs / tile.width), base[1], base[2]];
    }
    case 'matrix': return [base[0], Math.ceil((height + start % 2) / tile.height), base[2]];
    case 'matrix-pool': return [base[0], Math.ceil(height * 2 / tile.height), base[2]];
    case 'quad-decoder':
    case 'quad': return [base[0], Math.ceil((height + start % 2) / tile.height), 1];
    case 'quad-pool': return [base[0], Math.ceil(height * 2 / tile.height), 1];
    case 'pool':
    case 'rgb': return [base[0], Math.ceil(height / 8), base[2]];
  }
}
