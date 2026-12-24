import { roundUp } from '../kernels/common.js';
import type { FrameLayout } from './frame.js';
import type { ViewportRegion } from './input.js';
import { viewportAlignment, viewportLevels, viewportMinWidth, type ViewportModel } from './model.js';

// Walk the encoder and decoder footprint on the output lattice. Include the
// widest pyramid filter on the coarsest lattice plus every learned upsample.
export function windowHalo(model: ViewportModel) {
  let jump = 2;
  let radius = 1; // unshuffle
  for (const block of model.spec.blocks) {
    if (block.skip) {
      radius += jump / 2; // nearest-neighbor phase
      jump /= 2;
    }
    radius += jump * (block.spatial.kernel >> 1);
    if (block.pool) {
      radius += jump; // second sample in pool
      jump *= 2;
    }
  }
  const coarsestStep = 1 << (viewportLevels - 1);
  const filter = (model.spec.kernel >> 1) * coarsestStep;
  return roundUp(radius + filter + (coarsestStep * 2 - 1), viewportAlignment);
}

export function regionsFor(layout: FrameLayout, core: readonly [number, number], halo: number): ViewportRegion[] {
  const [w, h] = layout.output;
  const pw = Math.max(viewportMinWidth, roundUp(w, viewportAlignment));
  const ph = roundUp(h, viewportAlignment);
  const regions: ViewportRegion[] = [];
  for (let top = 0; top < h; top += core[1]) {
    const bottom = Math.min(h, top + core[1]);
    const y = Math.max(0, top - halo);
    const endY = Math.min(ph, roundUp(bottom + halo, viewportAlignment));
    for (let left = 0; left < w; left += core[0]) {
      const right = Math.min(w, left + core[0]);
      const x = Math.max(0, left - halo);
      const endX = Math.min(pw, Math.max(x + viewportMinWidth, roundUp(right + halo, viewportAlignment)));
      regions.push({ x, y, width: endX - x, height: endY - y, left, top, right, bottom });
    }
  }
  return regions;
}

interface AxisCandidate {
  core: number;
  coverage: number;
  parts: number;
}

function axisCandidates(logical: number, maximum: number, minPadded: number, halo: number): AxisCandidate[] {
  const padded = Math.max(minPadded, roundUp(logical, viewportAlignment));
  const sizes = new Set<number>([maximum]);
  const aligned = maximum / viewportAlignment;
  for (let count = 2; count <= aligned; ++count) {
    sizes.add(Math.ceil(aligned / count) * viewportAlignment);
  }
  return [...sizes].map(core => {
    let coverage = 0;
    let parts = 0;
    for (let first = 0; first < logical; first += core) {
      const begin = Math.max(0, first - halo);
      const end = Math.min(logical, first + core);
      coverage += Math.min(padded, Math.max(begin + minPadded, roundUp(end + halo, viewportAlignment))) - begin;
      parts++;
    }
    return { core, coverage, parts };
  });
}

export function regionCandidates(layout: FrameLayout, first: [number, number], halo: number) {
  const xs = axisCandidates(layout.output[0], first[0], viewportMinWidth, halo);
  const ys = axisCandidates(layout.output[1], first[1], viewportAlignment, halo);
  const choices: { core: [number, number]; pixels: number; parts: number }[] = [];
  for (const x of xs) {
    for (const y of ys) {
      if (x.core !== first[0] || y.core !== first[1]) {
        choices.push({ core: [x.core, y.core], pixels: x.coverage * y.coverage, parts: x.parts * y.parts });
      }
    }
  }
  return [first, ...choices.sort((a, b) => a.pixels - b.pixels || a.parts - b.parts).map(choice => choice.core)];
}
