import { allocateActivationSlots, type ActivationInterval } from '../activationPlan.js';
import type { OIDNGPUDevice } from '../gpuTypes.js';
import { selectSubgroupMatrixConfig } from '../kernels/subgroupMatrix.js';
import { uniformBufferBytes } from '../kernels/weights.js';
import { roundUp } from '../kernels/common.js';
import type { FrameLayout } from './frame.js';
import { viewportFrameBytes } from './frame.js';
import {
  embeddingJobs, exposureBinEdge, exposureJobs, geometryJob, materialJob, materialWords, warpJob, type ViewportRegion
} from './input.js';
import {
  viewportAlignment, viewportLevels, viewportScalar, type ViewportConv, type ViewportModel
} from './model.js';
import type { NativeSubgroupMatrixConfig } from '../nativeUNetCore.js';
import { packViewportConv, poolingJob, quantConvJobs, skipJob, type ViewportDot, type ViewportScalarDot } from './network.js';
import { directJobs, planExpansion, supportsViewportTiles, type Expansion } from './tiled.js';
import { winogradJobs } from './winograd.js';
import { selectViewportMatrix } from './matrix.js';
import { downsampleJob, filterJob, firstPyramidJob, outputJob } from './reconstruct.js';
import { regionCandidates, regionsFor, windowHalo } from './regions.js';
import { workgroupX, workgroupY, type DispatchUniform, type ShaderJob } from './shader.js';

interface Persistent {
  name: string;
  bytes: number;
  history?: string;
  data?: Uint8Array;
}

export interface ViewportLimits {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxStorageBuffersPerShaderStage: number;
  maxComputeWorkgroupsPerDimension: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
  maxComputeWorkgroupSizeY: number;
  maxComputeWorkgroupStorageSize: number;
}

export interface ViewportPlanOptions {
  maxMemoryBytes?: number;
  /** Maximum size of each nonoverlapping output region, in pixels. */
  tileSize?: readonly [number, number];
  dot?: ViewportDot;
  matrix?: NativeSubgroupMatrixConfig;
  shaderF16?: boolean;
}

export interface ViewportMemory {
  weights: number;
  history: number;
  scratch: number;
  external: number;
  total: number;
  largestBinding: number;
}

export interface ViewportGrid {
  columns: number;
  rows: number;
  overlap: number;
  inputPixelCount: number;
  inputShapeCount: number;
  tileWidth: number;
  tileHeight: number;
}

export interface ViewportPlan {
  layout: FrameLayout;
  jobs: ShaderJob[];
  prewarm: ShaderJob[];
  persistent: Persistent[];
  uniforms: DispatchUniform[];
  slots: { capacity: number; values: string[] }[];
  memory: ViewportMemory;
  regions: number;
  grid: ViewportGrid;
  dot: ViewportDot | 'tiled';
}

type PanelKind = 'direct' | 'winograd' | 'winograd-i32';

export function viewportCapabilities(device: OIDNGPUDevice) {
  return { shaderF16: device.features.has('shader-f16'), matrix: selectSubgroupMatrixConfig(device) };
}

export function viewportWeights(model: ViewportModel, limits: ViewportLimits, options: ViewportPlanOptions) {
  const matrix = options.matrix && selectViewportMatrix(options.matrix, limits);
  const dot = options.dot ?? (matrix ? 'matrix' : 'unpack');
  if (dot !== 'matrix' && dot !== 'packed' && dot !== 'unpack') throw new Error('Unknown Viewport integer dot product mode');
  if (dot === 'matrix' && !matrix) throw new Error('Exact Viewport matrix convolution requires subgroup matrices with float32 accumulation and sufficient workgroup limits');
  const kernels: ConvKernels = {
    dot: dot === 'matrix' ? 'packed' : dot,
    matrix: dot === 'matrix' ? matrix : undefined,
    tiled: options.dot === undefined && !matrix && !!options.shaderF16 && supportsViewportTiles(limits),
    shaderF16: options.shaderF16 ?? false,
    expansions: new Map<string, Expansion>(),
    panels: new Map<string, PanelKind>()
  };
  const weights: Persistent[] = [];
  const add = (conv: ViewportConv, head = false) => {
    const { data, panel } = packViewportConv(model, conv, kernels.tiled ? 'tiled' : kernels.matrix, head);
    weights.push({ name: conv.name, bytes: data.byteLength, data });
    if (panel) {
      kernels.panels.set(conv.name, panel.integer ? 'winograd-i32' : panel.winograd ? 'winograd' : 'direct');
      weights.push({ name: conv.name + '/matrix', bytes: panel.data.byteLength, data: panel.data });
    }
  };
  for (const conv of model.spec.embed) add(conv);
  for (const block of model.spec.blocks) {
    add(block.spatial);
    if (block.expand) add(block.expand);
    if (block.project) add(block.project);
    if (block.head) add(block.head.conv, true);

    // Pair only direct passes so that both cover the same pixels per dispatch.
    const consumer = block.project ?? block.head?.conv;
    if (block.expand && consumer &&
        kernels.panels.get(block.expand.name) === 'direct' && kernels.panels.get(consumer.name) === 'direct') {
      kernels.expansions.set(block.name, kernels.tiled
        ? planExpansion(block.expand, consumer, block.pool, limits)
        : { conv: block.expand, fusedThreads: 0, pool: false });
    }
  }
  const selected: ViewportPlan['dot'] = kernels.tiled ? 'tiled' : dot;
  return { weights, kernels, dot: selected };
}

function viewportPersistent(layout: FrameLayout) {
  const temporal = layout.kind === 'temporal';
  const inputPixels = layout.input[0] * layout.input[1];
  const outputPixels = layout.output[0] * layout.output[1];
  const persistent: Persistent[] = [{ name: 'frame', bytes: viewportFrameBytes }];
  const addHistory = (role: string, bytes: number) => {
    if (temporal) persistent.push({ name: 'previous' + role, bytes, history: role });
    persistent.push({ name: 'next' + role, bytes, history: temporal ? role : undefined });
  };
  addHistory('Exposure', 4);
  addHistory('Color', outputPixels * 8);
  if (temporal) {
    addHistory('Hidden', outputPixels * 8);
    addHistory('Depth', inputPixels * 4);
  }
  return persistent;
}

interface ConvKernels {
  expansions: Map<string, Expansion>;
  dot: ViewportScalarDot;
  matrix?: ReturnType<typeof selectViewportMatrix>;
  shaderF16: boolean;
  tiled: boolean;
  panels: Map<string, PanelKind>;
}

interface ConvSchedule extends ConvKernels {
  compact: boolean;
  patchLimit: number;
  prewarm?: ShaderJob[];
}

interface LayerInputs {
  residual?: string;
  headChannels?: number;
  skip?: string;
  expand?: Expansion;
}

function regionalJobs(model: ViewportModel, layout: FrameLayout, region: ViewportRegion, kernels: ConvSchedule) {
  const temporal = layout.kind === 'temporal';
  const { width, height } = region;
  const scratch = new Map<string, number>();
  const jobs: ShaderJob[] = [];
  const start = (name: string, bytes: number) => scratch.set(name, bytes);

  if (temporal) {
    start('warped', width * height * 24);
    jobs.push(warpJob(layout, region));
  }
  jobs.push(...embeddingJobs(model, layout, region, kernels.shaderF16, kernels.tiled || !!kernels.matrix, start));
  let w = width / 2;
  let h = height / 2;
  let activation = 'embedded';
  const skips = [activation];
  const heads: { value: string; channels: number }[] = [];

  // Only Winograd changes when a resize crosses the memory budget.
  // One stripe of each alternate pipeline is enough to populate the cache.
  const prewarm = kernels.prewarm?.length === 0 ? kernels.prewarm : undefined;
  const conv = (layer: ViewportConv, src: string, extra?: LayerInputs) => {
    const { residual, headChannels, skip, expand } = extra ?? {};
    const output = layer.name + '/out';
    start(output, headChannels === undefined
      ? w * h * layer.output / (expand?.pool ? 4 : 1)
      : w * h * 16 * Math.ceil(headChannels / 4));
    const options = {
      dot: kernels.dot, headChannels, residual: residual === undefined ? undefined : {
        value: residual, scale: viewportScalar(model.tensors.get(layer.name + '.residual_scale')!)
      }
    };
    const shape = { width: w, height: h };
    const matrix = kernels.matrix;
    const panel = kernels.panels.get(layer.name);
    if (panel === 'winograd' || panel === 'winograd-i32') {
      const transform = { ...options, matrix, shaderF16: kernels.shaderF16, integer: panel === 'winograd-i32',
        skip, compact: kernels.compact, patchLimit: kernels.patchLimit };
      jobs.push(...winogradJobs(layer, src, shape, transform, start));
      if (prewarm) prewarm.push(...winogradJobs(layer, src, shape, { ...transform, compact: !kernels.compact }));
    } else if (panel === 'direct') jobs.push(...directJobs(layer, src, shape, options, start, matrix, expand));
    else jobs.push(...quantConvJobs(layer, src, shape, options));
    return output;
  };
  for (const block of model.spec.blocks) {
    let fusedSkip: string | undefined;
    if (block.skip) {
      w *= 2;
      h *= 2;
      const skip = skips.pop()!;
      const panel = kernels.panels.get(block.spatial.name);
      if (panel === 'winograd' || panel === 'winograd-i32') fusedSkip = skip;
      else {
        const value = block.name + '/skip';
        start(value, w * h * block.spatial.input);
        jobs.push(skipJob(activation, skip, value, w, h, block.spatial.input));
        activation = value;
      }
    }
    const spatial = conv(block.spatial, activation, { skip: fusedSkip });
    const expand = kernels.expansions.get(block.name);
    const expanded = block.expand && !expand ? conv(block.expand, spatial) : spatial;
    activation = block.project ? conv(block.project, expanded, { residual: spatial, expand }) : expanded;
    if (block.head) {
      const { level, channels } = block.head;
      const value = conv(block.head.conv, activation, { headChannels: channels, expand: block.project ? undefined : expand });
      heads[level] = { value, channels };
    }
    if (block.pool) {
      w /= 2;
      h /= 2;
      if (!expand?.pool) {
        const pooled = block.name + '/pool';
        start(pooled, w * h * block.spatial.output);
        jobs.push(poolingJob(activation, pooled, w, h, block.spatial.output));
        activation = pooled;
      }
      skips.push(activation);
    }
    if (block.name === 'enc3') skips.pop(); // the bottleneck consumes this value directly
  }
  start('pyramid0', width * height * 8);
  jobs.push(firstPyramidJob(model, layout, region, heads[0].value));
  for (let level = 1; level < viewportLevels; ++level) {
    start('pyramid' + level, (width >> level) * (height >> level) * 8);
    jobs.push(downsampleJob(level, width >> level, height >> level));
  }
  for (let level = viewportLevels - 1; level >= 0; --level) {
    if (level > 0) start('filtered' + level, (width >> level) * (height >> level) * 8);
    jobs.push(filterJob(model, layout, region, level, heads[level].channels, heads[level].value));
  }
  return { scratch, jobs };
}

function graph(
  model: ViewportModel, layout: FrameLayout, regions: ViewportRegion[], kernels: ConvSchedule
) {
  const temporal = layout.kind === 'temporal';
  const inputPixels = layout.input[0] * layout.input[1];
  const material = materialWords(temporal);
  const scratch = new Map<string, number>([
    ['exposureBins', Math.ceil(layout.input[0] / exposureBinEdge) *
      Math.ceil(layout.input[1] / exposureBinEdge) * 4],
    ['material', inputPixels * material.base * 4]
  ]);
  const jobs = exposureJobs(layout);
  jobs.push(materialJob(layout));
  if (temporal) {
    scratch.set('materialExtra', inputPixels * material.temporal * 4);
    scratch.set('geometry', inputPixels * 8);
    jobs.push(geometryJob(model, layout));
  }
  regions.forEach((region, index) => {
    const local = regionalJobs(model, layout, region, kernels);
    const prefix = `region${index}/`;
    for (const [name, bytes] of local.scratch) scratch.set(prefix + name, bytes);
    for (const job of local.jobs) {
      jobs.push({ ...job, bindings: job.bindings.map(binding => local.scratch.has(binding.value)
        ? { ...binding, value: prefix + binding.value } : binding) });
    }
  });
  jobs.push(outputJob(layout));
  const slots = scratchSlots(jobs, scratch, kernels.panels.size > 0);
  const uniforms = [...new Map(jobs.map(({ uniform }) => [uniform.name, uniform])).values()];
  const bytes = slotBytes(slots) + uniforms.reduce((n, u) => n + uniformBufferBytes(u.values.length), 0);
  const largest = slots.reduce((n, slot) => Math.max(n, slot.capacity), 0);
  return { jobs, slots, uniforms, bytes, largest };
}

function slotBytes(slots: ViewportPlan['slots']) {
  return slots.reduce((n, slot) => n + slot.capacity, 0);
}

function scratchSlots(jobs: ShaderJob[], scratch: Map<string, number>, tryReverse: boolean) {
  const intervals = new Map<string, ActivationInterval>();
  jobs.forEach((job, i) => {
    for (const binding of job.bindings) {
      const bytes = scratch.get(binding.value);
      if (bytes === undefined) continue;
      const interval = intervals.get(binding.value);
      if (interval) interval.lastRead = i;
      else intervals.set(binding.value, { value: binding.value, bytes, firstWrite: i, lastRead: i });
    }
  });
  const live = [...intervals.values()];
  const slots = allocateActivationSlots(live, true);
  if (!tryReverse) return slots;
  // The greedy allocator can grow different slots as the decoder returns
  // to full resolution. Reversing lifetimes preserves all conflicts and
  // lets the largest decoder values choose their slots first.
  const backward = live.map(({ value, bytes, firstWrite, lastRead }) => ({
    value, bytes, firstWrite: jobs.length - lastRead, lastRead: jobs.length - firstWrite
  })).sort((a, b) => a.firstWrite - b.firstWrite);
  const reverse = allocateActivationSlots(backward, true);
  return slotBytes(reverse) < slotBytes(slots) ? reverse : slots;
}

export function planViewportFrame(
  model: ViewportModel, layout: FrameLayout, limits: ViewportLimits, options: ViewportPlanOptions = {},
  prepared?: ReturnType<typeof viewportWeights>, warmVariants = false
): ViewportPlan {
  const weights = prepared ?? viewportWeights(model, limits, options);
  let plan = fitViewportFrame(model, layout, limits, options, weights, warmVariants);
  // Only newly recorded weights can change layout. Cached weights are shared across frames.
  const canRepack = !prepared && weights.dot === 'tiled' && options.maxMemoryBytes !== undefined;
  if (canRepack && typeof plan === 'string') {
    const integer = viewportWeights(model, limits, { ...options, dot: 'unpack' });
    plan = fitViewportFrame(model, layout, limits, options, integer, false);
  }
  if (typeof plan === 'string') throw new Error(plan);
  return plan;
}

function fitViewportFrame(
  model: ViewportModel, layout: FrameLayout, limits: ViewportLimits, options: ViewportPlanOptions,
  prepared: ReturnType<typeof viewportWeights>, warmVariants: boolean
): ViewportPlan | string {
  const budget = options.maxMemoryBytes ?? Infinity;
  if (!(budget > 0)) throw new Error('Viewport memory budget must be positive');
  const { weights, kernels, dot } = prepared;
  const persistent = [...viewportPersistent(layout), ...weights];
  const bound = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize, 0xffffffff);
  const permanent = persistent.reduce((total, item) => total + item.bytes, 0);
  const weightBytes = weights.reduce((total, item) => total + item.bytes, 0);
  const external = layout.roles.reduce((total, role) => total + layout.pixels[role].bytes, 0);
  const fixedLargest = Math.max(persistent.reduce((n, item) => Math.max(n, item.bytes), 0),
    layout.roles.reduce((n, role) => Math.max(n, layout.pixels[role].bytes), 0));
  if (fixedLargest > bound || permanent > budget) {
    return `Viewport persistent resources need ${permanent} bytes and a ${fixedLargest}-byte binding (limits ${budget} and ${bound})`;
  }
  const minBindings = layout.kind === 'temporal' ? 8 : 4;
  if (limits.maxStorageBuffersPerShaderStage < minBindings || limits.maxComputeInvocationsPerWorkgroup < workgroupX * workgroupY ||
      limits.maxComputeWorkgroupSizeX < workgroupX || limits.maxComputeWorkgroupSizeY < workgroupY) {
    throw new Error('Device compute limits are too low for the Viewport kernels');
  }
  const [w, h] = layout.output;
  const full: [number, number] = [roundUp(w, viewportAlignment), roundUp(h, viewportAlignment)];
  let core: [number, number] = [...full];
  if (options.tileSize) {
    const [tileWidth, tileHeight] = options.tileSize;
    const invalid = (v: number) => !Number.isSafeInteger(v) || v < viewportAlignment || v % viewportAlignment !== 0;
    if (invalid(tileWidth) || invalid(tileHeight)) {
      throw new Error(`Viewport tile dimensions must be positive multiples of ${viewportAlignment}`);
    }
    core = [Math.min(full[0], options.tileSize[0]), Math.min(full[1], options.tileSize[1])];
  }
  const halo = windowHalo(model);
  // Reusing a stripe avoids repeating the transform for each output panel.
  // Try local transforms before accepting the extra halo work of a smaller region.
  const budgeted = kernels.tiled && budget < Infinity;
  const variants: ConvSchedule[] = [{ ...kernels, compact: false, patchLimit: bound }];
  if (budgeted) {
    variants.push({ ...kernels, compact: true, patchLimit: bound });
    if (warmVariants) for (const variant of variants) variant.prewarm = [];
  }
  const history = persistent.reduce((n, item) => n + (item.history ? item.bytes : 0), 0);
  let smallest = Infinity;
  let smallestBinding = Infinity;
  const fits = ({ bytes, largest }: ReturnType<typeof graph>) => {
    const total = permanent + bytes;
    const largestBinding = Math.max(fixedLargest, largest);
    smallest = Math.min(smallest, total);
    smallestBinding = Math.min(smallestBinding, largestBinding);
    return total <= budget && largestBinding <= bound;
  };
  for (const candidate of regionCandidates(layout, core, halo)) {
    const regions = regionsFor(layout, candidate, halo);
    const largest = regions.reduce((a, b) => a.width * a.height >= b.width * b.height ? a : b);
    for (const variant of variants) {
      // Reject oversized regions before building a potentially large grid.
      if (regions.length > 1 && !fits(graph(model, layout, [largest], variant))) continue;
      const plan = graph(model, layout, regions, variant);
      if (!fits(plan)) continue;
      const { jobs, slots, uniforms } = plan;
      const limit = limits.maxComputeWorkgroupsPerDimension;
      if (jobs.some(job => job.groupX > limit || job.groupY > limit)) continue;
      const total = permanent + plan.bytes;
      const largestBinding = Math.max(fixedLargest, plan.largest);
      const prewarm = variant.prewarm ?? [];
      const grid: ViewportGrid = {
        columns: Math.ceil(w / candidate[0]), rows: Math.ceil(h / candidate[1]), overlap: halo,
        inputPixelCount: regions.reduce((sum, region) => sum + region.width * region.height, 0),
        inputShapeCount: new Set(regions.map(region => `${region.width}x${region.height}`)).size,
        tileWidth: candidate[0], tileHeight: candidate[1]
      };
      return { layout, jobs, prewarm, slots, persistent, uniforms, regions: regions.length, grid, dot, memory: {
        weights: weightBytes, history, scratch: total - weightBytes - history, external, total, largestBinding
      } };
    }
  }
  return `Viewport plan cannot fit available limits (smallest tried: ${smallest} bytes, ${smallestBinding}-byte binding)`;
}
