import { allocateActivationSlots, type ActivationInterval } from '../activationPlan.js';
import type { FrameLayout } from './frame.js';
import { viewportFrameBytes } from './frame.js';
import {
  embedJob, exposureBinEdge, exposureJobs, featureJob, geometryJob, materialJob, warpJob, type ViewportRegion
} from './input.js';
import {
  viewportAlignment, viewportLevels, viewportMinWidth, viewportScalar, type ViewportConv, type ViewportModel
} from './model.js';
import { packViewportConv, poolingJob, quantConvJobs, skipJob, type ViewportDot } from './network.js';
import { downsampleJob, filterJob, firstPyramidJob, outputJob } from './reconstruct.js';
import { workgroupX, workgroupY, type ShaderJob } from './shader.js';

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
}

export interface ViewportPlanOptions {
  maxMemoryBytes?: number;
  /** Maximum size of each nonoverlapping output region, in pixels. */
  tileSize?: readonly [number, number];
  dot?: ViewportDot;
}

export interface ViewportMemory {
  weights: number;
  history: number;
  scratch: number;
  external: number;
  total: number;
  largestBinding: number;
}

export interface ViewportPlan {
  layout: FrameLayout;
  jobs: ShaderJob[];
  persistent: Persistent[];
  slots: { capacity: number; values: string[] }[];
  memory: ViewportMemory;
  regions: number;
  dot: ViewportDot;
}

function roundUp(n: number, alignment: number) {
  return Math.ceil(n / alignment) * alignment;
}

// Walk the encoder and decoder footprint on the output lattice. Include the
// widest pyramid filter on the coarsest lattice plus every learned upsample.
function windowHalo(model: ViewportModel) {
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

function regionsFor(layout: FrameLayout, core: readonly [number, number], halo: number): ViewportRegion[] {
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

export function viewportWeights(model: ViewportModel): Persistent[] {
  const weights: Persistent[] = [];
  const add = (conv: ViewportConv) => {
    const data = packViewportConv(model, conv);
    weights.push({ name: conv.name, bytes: data.length, data });
  };
  for (const conv of model.spec.embed) add(conv);
  for (const block of model.spec.blocks) {
    add(block.spatial);
    if (block.expand) add(block.expand);
    if (block.project) add(block.project);
    if (block.head) add(block.head.conv);
  }
  return weights;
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

function regionalJobs(model: ViewportModel, layout: FrameLayout, region: ViewportRegion, dot: ViewportDot) {
  const temporal = layout.kind === 'temporal';
  const { width, height } = region;
  const scratch = new Map<string, number>();
  const jobs: ShaderJob[] = [];
  const start = (name: string, bytes: number) => scratch.set(name, bytes);

  if (temporal) {
    start('warped', width * height * 24);
    jobs.push(warpJob(layout, region));
  }
  start('features', width * height * (temporal ? 40 : 20));
  start('embedded', width * height * 32);
  jobs.push(featureJob(layout, region), embedJob(model, layout, region));
  let w = width / 2;
  let h = height / 2;
  let activation = 'embedded';
  const skips = [activation];
  const heads: { value: string; channels: number }[] = [];

  const conv = (layer: ViewportConv, src: string, residual?: string, headChannels?: number) => {
    const output = layer.name + '/out';
    start(output, headChannels === undefined
      ? w * h * layer.output
      : w * h * 16 * Math.ceil(headChannels / 4));
    jobs.push(...quantConvJobs(layer, src, { width: w, height: h }, {
      dot, headChannels, residual: residual === undefined ? undefined : {
        value: residual, scale: viewportScalar(model.tensors.get(layer.name + '.residual_scale')!)
      }
    }));
    return output;
  };
  for (const block of model.spec.blocks) {
    if (block.skip) {
      w *= 2;
      h *= 2;
      const skip = skips.pop()!;
      const value = block.name + '/skip';
      start(value, w * h * block.spatial.input);
      jobs.push(skipJob(activation, skip, value, w, h, block.spatial.input));
      activation = value;
    }
    const spatial = conv(block.spatial, activation);
    const expanded = block.expand ? conv(block.expand, spatial) : spatial;
    activation = block.project ? conv(block.project, expanded, spatial) : expanded;
    if (block.head) {
      const { level, channels } = block.head;
      heads[level] = { value: conv(block.head.conv, activation, undefined, channels), channels };
    }
    if (block.pool) {
      w /= 2;
      h /= 2;
      const pooled = block.name + '/pool';
      start(pooled, w * h * block.spatial.output);
      jobs.push(poolingJob(activation, pooled, w, h, block.spatial.output));
      activation = pooled;
      skips.push(pooled);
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
  model: ViewportModel, layout: FrameLayout, regions: ViewportRegion[], dot: ViewportDot
) {
  const temporal = layout.kind === 'temporal';
  const inputPixels = layout.input[0] * layout.input[1];
  const scratch = new Map<string, number>([
    ['exposureBins', Math.ceil(layout.input[0] / exposureBinEdge) *
      Math.ceil(layout.input[1] / exposureBinEdge) * 4],
    ['material', inputPixels * (temporal ? 24 : 16)]
  ]);
  const jobs = exposureJobs(layout);
  jobs.push(materialJob(layout));
  if (temporal) {
    scratch.set('geometry', inputPixels * 8);
    jobs.push(geometryJob(model, layout));
  }
  regions.forEach((region, index) => {
    const local = regionalJobs(model, layout, region, dot);
    const prefix = `region${index}/`;
    for (const [name, bytes] of local.scratch) scratch.set(prefix + name, bytes);
    for (const job of local.jobs) {
      jobs.push({ ...job, bindings: job.bindings.map(binding => local.scratch.has(binding.value)
        ? { ...binding, value: prefix + binding.value } : binding) });
    }
  });
  jobs.push(outputJob(layout));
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
  return { jobs, slots: allocateActivationSlots([...intervals.values()], true) };
}

function smallerCore(core: [number, number], halo: number): [number, number] {
  const next = (edge: number) => Math.max(viewportAlignment, Math.floor(edge / 2 / viewportAlignment) * viewportAlignment);
  // Prefer row strips. Once a row core is smaller than the repeated boundary,
  // reduce the larger axis to keep the window area and overlap balanced.
  if (core[1] > halo || (core[1] > viewportAlignment && core[1] >= core[0])) return [core[0], next(core[1])];
  return [next(core[0]), core[1]];
}

export function planViewportFrame(
  model: ViewportModel, layout: FrameLayout, limits: ViewportLimits, options: ViewportPlanOptions = {},
  weights = viewportWeights(model)
): ViewportPlan {
  const budget = options.maxMemoryBytes ?? Infinity;
  if (!(budget > 0)) throw new Error('Viewport memory budget must be positive');
  const dot = options.dot ?? 'unpack';
  if (dot !== 'packed' && dot !== 'unpack') throw new Error('Unknown Viewport integer dot product mode');
  const persistent = [...viewportPersistent(layout), ...weights];
  const bound = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize, 0xffffffff);
  const permanent = persistent.reduce((total, item) => total + item.bytes, 0);
  const weightBytes = weights.reduce((total, item) => total + item.bytes, 0);
  const external = layout.roles.reduce((total, role) => total + layout.pixels[role].bytes, 0);
  const fixedLargest = Math.max(persistent.reduce((n, item) => Math.max(n, item.bytes), 0),
    layout.roles.reduce((n, role) => Math.max(n, layout.pixels[role].bytes), 0));
  if (fixedLargest > bound || permanent > budget) {
    throw new Error(`Viewport persistent resources need ${permanent} bytes and a ${fixedLargest}-byte binding (limits ${budget} and ${bound})`);
  }
  const minBindings = layout.kind === 'temporal' ? 7 : 4;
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
  let smallest = Infinity;
  let smallestBinding = Infinity;
  for (;;) {
    const regions = regionsFor(layout, core, halo);
    const largest = regions.reduce((a, b) => a.width * a.height >= b.width * b.height ? a : b);
    const sample = graph(model, layout, [largest], dot);
    const sampleBytes = sample.slots.reduce((total, slot) => total + slot.capacity, permanent);
    const sampleBinding = sample.slots.reduce((n, slot) => Math.max(n, slot.capacity), fixedLargest);
    if (sampleBytes > budget || sampleBinding > bound) {
      smallest = Math.min(smallest, sampleBytes);
      smallestBinding = Math.min(smallestBinding, sampleBinding);
      if (core[0] === viewportAlignment && core[1] === viewportAlignment) break;
      core = smallerCore(core, halo);
      continue;
    }
    const { jobs, slots } = regions.length === 1 ? sample : graph(model, layout, regions, dot);
    const bands = new Map<string, Persistent>();
    for (const { band } of jobs) {
      if (band && !bands.has(band.name)) {
        const data = new Uint8Array(8);
        const view = new DataView(data.buffer);
        view.setUint32(0, band.first, true);
        view.setUint32(4, band.rows, true);
        bands.set(band.name, { name: band.name, bytes: 8, data });
      }
    }
    const scratch = slots.reduce((total, slot) => total + slot.capacity, 0);
    const total = permanent + scratch + bands.size * 8;
    const largestBinding = slots.reduce((n, slot) => Math.max(n, slot.capacity), fixedLargest);
    smallest = Math.min(smallest, total);
    smallestBinding = Math.min(smallestBinding, largestBinding);
    const dispatchFits = jobs.every(job => job.groupX <= limits.maxComputeWorkgroupsPerDimension &&
      job.groupY <= limits.maxComputeWorkgroupsPerDimension);
    if (total <= budget && largestBinding <= bound && dispatchFits) {
      return { layout, jobs, slots, persistent: [...persistent, ...bands.values()], regions: regions.length, dot, memory: {
        weights: weightBytes,
        history: persistent.reduce((n, item) => n + (item.history ? item.bytes : 0), 0),
        scratch: total - persistent.reduce((n, item) => n + (item.data || item.history ? item.bytes : 0), 0),
        external, total, largestBinding
      } };
    }
    if (core[0] === viewportAlignment && core[1] === viewportAlignment) break;
    core = smallerCore(core, halo);
  }
  throw new Error(`Viewport plan cannot fit available limits (smallest tried: ${smallest} bytes, ${smallestBinding}-byte binding)`);
}
