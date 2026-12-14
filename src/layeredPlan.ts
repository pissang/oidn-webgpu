import type { ExecutableModelNode, ModelExecutionPlan, ModelValueShape, PlannedModelNode } from './graphOptimizer.js';
import type { ColumnWindow } from './tileScheduler.js';

export const LAYERED_BANDS = [256, 128, 64, 32, 16, 8, 4, 1] as const;
export const LAYERED_BUDGET = 448 * 1024 * 1024;
/** Largest per-dispatch uniform, in bytes (eight row words and eight layer words). */
export const LAYERED_UNIFORM_BYTES = 64;
export const LAYERED_PARAM_ALLOWANCE = 256 * 1024;
/** Most vertical slices a strip layout splits an image into to fit the budget. */
export const LAYERED_MAX_COLUMNS = 4;
/**
 * Shortest band, in input rows, preferred over another column. Shorter bands
 * multiply dispatches and cost more than the seam context of one more column.
 */
export const LAYERED_MIN_PREFERRED_BAND = 64;

export interface Rows {
  start: number;
  end: number;
}

interface Surface {
  size: number;
  offset: number;
}

interface LayeredBuffer {
  surface: string;
  origin: number;
  ring: number;
}

export interface LayeredJob {
  kind: 'pack' | 'network' | 'output';
  /** Index into `LayeredPlan.columns`; the columns replay the same jobs in order. */
  column: number;
  node?: PlannedModelNode;
  stage: number;
  rows: Rows;
  inputs: LayeredBuffer[];
  output?: LayeredBuffer;
}

export interface LayeredPlan {
  /** Network plan of one column window. */
  image: ModelExecutionPlan;
  columns: readonly ColumnWindow[];
  /** Seam context of each column window; 0 for one column. */
  overlap: number;
  jobs: LayeredJob[];
  surfaces: Map<string, Surface>;
  arenaBytes: number;
  outputBytes: number;
  largestBinding: number;
  band: number;
  inputPixelCount: number;
}

/** A cost unit for pacing. Measurements calibrate each stage independently. */
export function layeredWork(plan: LayeredPlan, job: LayeredJob) {
  const rows = job.rows.end - job.rows.start;
  if (!job.node) return 25_000_000 + rows * plan.image.inputShape.width * 32;
  const { node, outputShape } = job.node;
  const packed = (id: string) => Math.ceil(plan.image.valueShapes.get(id)!.channels / 4) * 4;
  const channels = Math.ceil(outputShape.channels / 4) * 4;
  let k: number;
  if (node.op === 'fusedUpsampleConcatConv2d') {
    k = node.inputs.reduce((sum, { value, upsample }) => sum + packed(value) * (upsample ? 4 : 9), 0);
  } else {
    k = packed(layerInputs(node)[0]) * (node.op === 'maxPool2d' ? 1 : 9);
  }
  const pooling = node.op === 'fusedConvReluMaxPool2d' ? node.pool.stride ** 2 : 1;
  return 25_000_000 + rows * outputShape.width * channels * k * pooling;
}

/** Retains the same slices and ordering while bounding work in a dispatch. */
export function splitLayeredDispatches(plan: LayeredPlan, forceMiddleRows: boolean) {
  const jobs = plan.jobs.flatMap((job) => {
    if (!job.node) return [job];
    const { start, end } = job.rows;
    const rows = end - start;
    const cost = layeredWork(plan, job);
    const maximum = Math.max(1, Math.floor(rows * 3_000_000_000 / cost));
    const middle = forceMiddleRows && job.stage >= 1 && job.stage <= 3;
    const target = middle ? Math.min(maximum, Math.ceil(job.node.outputShape.height / 2)) : maximum;
    if (target >= rows) return [job];
    const step = Math.max(1, target - target % 2);
    const chunks = [];
    for (let first = start; first < end; first += step) {
      chunks.push({ ...job, rows: { start: first, end: Math.min(end, first + step) } });
    }
    return chunks;
  });
  return { ...plan, jobs };
}

export function layerInputs(node: ExecutableModelNode): string[] {
  switch (node.op) {
    case 'fusedUpsampleConcatConv2d': return node.inputs.map(({ value }) => value);
    case 'conv2d':
    case 'fusedConvReluMaxPool2d':
    case 'maxPool2d': return [node.input];
    default: throw new Error(`Unsupported layered operator ${node.op}`);
  }
}

function inputRows(node: ExecutableModelNode, rows: Rows): Rows[] {
  const context = (start: number, end: number): Rows => ({ start: start - 1, end: end + 1 });
  switch (node.op) {
    case 'conv2d': return [context(rows.start, rows.end)];
    case 'maxPool2d': return [{ start: rows.start * node.stride, end: (rows.end - 1) * node.stride + node.size }];
    case 'fusedConvReluMaxPool2d':
      return [context(rows.start * node.pool.stride, (rows.end - 1) * node.pool.stride + node.pool.size)];
    case 'fusedUpsampleConcatConv2d': {
      const { start, end } = context(rows.start, rows.end);
      return node.inputs.map(({ upsample }) => upsample
        ? { start: Math.floor(start / upsample.scale), end: Math.ceil(end / upsample.scale) }
        : { start, end });
    }
    default: throw new Error(`Unsupported layered operator ${node.op}`);
  }
}

function requiredRows(plan: ModelExecutionPlan, nodes: readonly PlannedModelNode[], output: Rows) {
  const required = new Map([[nodes.at(-1)!.node.id, output]]);
  for (const { node } of nodes.toReversed()) {
    const ranges = inputRows(node, required.get(node.id)!);
    layerInputs(node).forEach((id, input) => {
      const { start, end } = ranges[input];
      const previous = required.get(id);
      required.set(id, {
        start: Math.max(0, Math.min(start, previous?.start ?? start)),
        end: Math.min(plan.valueShapes.get(id)!.height, Math.max(end, previous?.end ?? end))
      });
    });
  }
  return required;
}

function layerPhases(plan: ModelExecutionPlan) {
  const nodes = plan.plannedNodes;
  const width = plan.inputShape.width;
  const firstAt = (scale: number) => nodes.findIndex(({ outputShape }) => outputShape.width * scale === width);
  const lastAt = (scale: number) => nodes.findLastIndex(({ outputShape }) => outputShape.width * scale === width);
  const a = firstAt(2), b = firstAt(4), c = lastAt(4), d = lastAt(2);
  if (!(0 < a && a < b && b < c && c < d && d < nodes.length - 1)) return undefined;

  const phases = [
    nodes.slice(0, a + 1), nodes.slice(a + 1, b + 1), nodes.slice(b + 1, c + 1),
    nodes.slice(c + 1, d + 1), nodes.slice(d + 1)
  ];
  // Each stage carries only its boundary activations. Reject a graph with a
  // skip across a cut whose lifetime this workspace layout cannot represent.
  const terminal = phases.map((phase) => phase.at(-1)!.node.id);
  const external: string[][] = [[], [terminal[0]], [terminal[1]], [terminal[0], terminal[2]], [terminal[3]]];
  for (const [index, phase] of phases.entries()) {
    const available = new Set(external[index]);
    if (index === 0 || index === 4) available.add(plan.spec.input);
    for (const { node } of phase) {
      if (!layerInputs(node).every((id) => available.has(id))) return undefined;
      available.add(node.id);
    }
  }
  return phases;
}

function surfaceSize(shape: ModelValueShape, rowCount: number, scalarBytes: number, alignment: number) {
  const bytes = shape.width * rowCount * Math.ceil(shape.channels / 4) * 4 * scalarBytes;
  return Math.ceil(bytes / alignment) * alignment;
}

/** Lower bound while the half-resolution decoder reads both saved features. */
export function layeredMinimumArena(plan: ModelExecutionPlan, alignment: number) {
  const phases = layerPhases(plan);
  if (!phases) return undefined;
  return [0, 2, 3].reduce((bytes, stage) => {
    const { outputShape } = phases[stage].at(-1)!;
    return bytes + surfaceSize(outputShape, outputShape.height, 2, alignment);
  }, 0);
}

function place(surfaces: Map<string, Surface>, usages: Map<string, { first: number; last: number }>, sizes: Map<string, number>, fixed?: string) {
  const entries = [...sizes].sort((a, b) => b[1] - a[1]);
  const local = new Map<string, Surface>();
  if (fixed) local.set(fixed, { offset: 0, size: sizes.get(fixed)! });
  for (const [id, size] of entries) {
    if (id === fixed) continue;
    const time = usages.get(id)!;
    const conflicts = [...local].filter(([other]) => {
      const lifetime = usages.get(other)!;
      return lifetime.first <= time.last && lifetime.last >= time.first;
    }).map(([, span]) => span).sort((a, b) => a.offset - b.offset);
    let offset = 0;
    for (const span of conflicts) {
      if (offset + size <= span.offset) break;
      offset = Math.max(offset, span.offset + span.size);
    }
    local.set(id, { offset, size });
  }
  for (const [id, span] of local) surfaces.set(id, span);
  return [...local.values()].reduce((top, { offset, size }) => Math.max(top, offset + size), 0);
}

/**
 * Plans strips of one column window. `width` and `height` are the image's;
 * the columns replay the window's jobs one after another in the same arena.
 */
export function planLayeredImage(
  image: ModelExecutionPlan,
  width: number,
  height: number,
  band: number,
  alignment: number,
  columns: readonly ColumnWindow[] = [{ inputX: 0, outputX: 0, outputWidth: width }],
  overlap = 0
): LayeredPlan | undefined {
  const phases = layerPhases(image);
  if (!phases) return undefined;

  const terminal = phases.map((phase) => phase.at(-1)!.node.id);
  const sizes = new Map<string, number>();
  const usages = new Map<string, { first: number; last: number }>();
  const group = Array.from({ length: phases.length }, () => new Map<string, number>());
  const surfaces = new Map<string, Surface>();
  const jobs: LayeredJob[] = [];
  let inputPixelCount = 0;
  const fullSize = (id: string, rowCount?: number) => {
    const shape: ModelValueShape = image.valueShapes.get(id)!;
    return surfaceSize(shape, rowCount ?? shape.height, id === image.spec.output ? 4 : 2, alignment);
  };
  const retained = new Set(terminal.slice(0, -1));
  for (const id of retained) sizes.set(id, fullSize(id));

  const touch = (key: string) => {
    const span = usages.get(key);
    if (span) span.last = jobs.length;
    else usages.set(key, { first: jobs.length, last: jobs.length });
  };
  const add = (job: LayeredJob) => {
    for (const buffer of job.inputs) touch(buffer.surface);
    if (job.output) touch(job.output.surface);
    jobs.push(job);
  };

  for (const [stage, nodes] of phases.entries()) {
    const stream = stage !== 2;
    const rolling = stage === 1 || stage === 3;
    const packsInput = stage === 0 || stage === 4;
    const endLayer = nodes.at(-1)!;
    const endHeight = endLayer.outputShape.height;
    const span = stream ? Math.max(1, Math.floor(band * endHeight / image.inputShape.height)) : endHeight;
    const demands: Map<string, Rows>[] = [];
    for (let start = 0; start < endHeight; start += span) {
      demands.push(requiredRows(image, nodes, { start, end: Math.min(start + span, endHeight) }));
    }

    const rings = new Map<string, number>();
    if (rolling) {
      for (const { node } of nodes.slice(0, -1)) {
        const capacity = Math.max(...demands.map((demand) => {
          const { start, end } = demand.get(node.id)!;
          return end - start;
        })) + 2;
        rings.set(node.id, capacity);
        group[stage].set(node.id, fullSize(node.id, capacity));
      }
    }

    const produced = new Map<string, number>();
    for (const [stripe, demand] of demands.entries()) {
      const view = (id: string): LayeredBuffer => {
        if (retained.has(id)) return { surface: id, origin: 0, ring: 0 };
        const ring = rings.get(id);
        if (ring) return { surface: id, origin: 0, ring };
        const rows = demand.get(id)!;
        const key = `${stage}/${stripe}/${id}`;
        group[stage].set(key, fullSize(id, rows.end - rows.start));
        return { surface: key, origin: rows.start, ring: 0 };
      };

      if (packsInput) {
        const rows = demand.get(image.spec.input)!;
        add({ kind: 'pack', column: 0, stage, rows, inputs: [], output: view(image.spec.input) });
        inputPixelCount += (rows.end - rows.start) * image.inputShape.width;
      }

      for (const layer of nodes) {
        const { node } = layer;
        const { start, end } = demand.get(node.id)!;
        const first = rolling ? Math.max(start, produced.get(node.id) ?? 0) : start;
        if (first === end) continue;
        add({
          kind: 'network', column: 0, stage, node: layer, rows: { start: first, end },
          inputs: layerInputs(node).map(view), output: view(node.id)
        });
        produced.set(node.id, end);
      }
      if (stage === 4) {
        const { start, end } = demand.get(image.spec.output)!;
        if (start < height) add({
          kind: 'output', column: 0, stage, rows: { start, end: Math.min(end, height) },
          inputs: [view(image.spec.output)]
        });
      }
    }
  }

  // Three long-lived boundary tensors sit at the arena ends. The middle can
  // alias their inactive regions before or after the half-resolution decoder.
  const [encoderHalf, encoderQuarter, decoderQuarter, decoderHalf] = terminal;
  const p = sizes.get(encoderHalf)!, q = sizes.get(decoderQuarter)!, d = sizes.get(decoderHalf)!;
  const b = sizes.get(encoderQuarter)!;
  group[1].set(encoderQuarter, b);
  group[2].set(encoderQuarter, b);
  const tops = group.map((entries, stage) => {
    if (stage === 1 || stage === 3) return [...entries.values()].reduce((sum, size) => sum + size, 0);
    if (stage === 2) return place(surfaces, usages, entries, encoderQuarter);
    const stripes = new Map<string, Map<string, number>>();
    for (const [id, size] of entries) {
      const prefix = id.split('/', 2).join('/');
      let stripe = stripes.get(prefix);
      if (!stripe) stripes.set(prefix, stripe = new Map());
      stripe.set(id, size);
    }
    return Math.max(...[...stripes.values()].map((stripe) => place(surfaces, usages, stripe)));
  });
  const arenaBytes = Math.max(p + tops[0], p + tops[1], p + q + tops[2], p + q + d + tops[3], d + tops[4]);
  surfaces.set(encoderHalf, { size: p, offset: arenaBytes - p });
  surfaces.set(decoderQuarter, { size: q, offset: arenaBytes - p - q });
  surfaces.set(decoderHalf, { size: d, offset: 0 });
  // The quarter-resolution encoder output is consumed at offset zero in the
  // next phase. Half-decoder rolling buffers are live together.
  let cursor = b;
  for (const [id, size] of group[1]) {
    if (id === encoderQuarter) continue;
    surfaces.set(id, { size, offset: cursor });
    cursor += size;
  }
  cursor = d;
  for (const [id, size] of group[3]) {
    surfaces.set(id, { size, offset: cursor });
    cursor += size;
  }
  for (const id of group[4].keys()) surfaces.get(id)!.offset += d;
  const outputBytes = Math.max(80, width * height * 16);
  const largestBinding = [...surfaces.values()].reduce((max, { size }) => Math.max(max, size), outputBytes);
  return {
    image, columns, overlap, surfaces, arenaBytes, outputBytes, largestBinding, band,
    jobs: columns.flatMap((_, column) => jobs.map((job) => ({ ...job, column }))),
    inputPixelCount: inputPixelCount * columns.length
  };
}
